package lab.astro;

import com.google.gson.FieldNamingPolicy;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;
import com.google.gson.annotations.SerializedName;
import com.google.gson.reflect.TypeToken;

import java.lang.reflect.Type;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

/** Client for the local Python API (python -m amateurastro.api). All calls are async: they never block the UI. */
public final class Api {

    // JSON uses snake_case (source_id); the records use camelCase (sourceId). Gson maps between them,
    // except for the astronomy names that are camelCase in the JSON too (logL, logTeff, logR).

    public record Planet(String plName, Double plOrbsmax, Double plRade, Double plBmasse, Double plOrbper,
                         Double plEqt) {}

    public record Simbad(String mainId, String otype, String spType) {}

    public record State(double ageYr, double mass, @SerializedName("logL") double logL,
                        @SerializedName("logTeff") double logTeff, @SerializedName("logR") double logR,
                        double teff, int phase, String phaseName, double eep, int nextPhase,
                        String nextPhaseName, double nextPhaseInYr, double lifetimeYr, boolean alive,
                        String fate) {}

    /** A Gaia star. Nullable fields (boxed Double) are values Gaia doesn't have for every star. */
    public record Star(String sourceId, double ra, double dec, Double distancePc,
                       Double photGMeanMag, Double bpRp, Double teff, Double lum, Double mass, Double radius,
                       Double mh, Double age, Double x, Double y, Double z,
                       // ML mass estimate (python/amateurastro/masses.py), for stars Gaia has no mass for:
                       Double massEst, Double massEstLo, Double massEstHi, String massMethod,
                       // only on /stars/{id}:
                       List<Planet> planets, Simbad simbad, State state, String stateNote,
                       Map<String, List<Param>> params) {

        public boolean onHrDiagram() { return teff != null && lum != null && teff > 0 && lum > 0; }

        /** Gaia's own mass if it has one, otherwise the ML estimate (or null). */
        public Double bestMass() { return mass != null ? mass : massEst; }

        public boolean massIsEstimate() { return mass == null && massEst != null; }

        public String label() { return simbad != null ? simbad.mainId() : "Gaia DR3 " + sourceId; }
    }

    /** One estimate of one parameter: median, 16-84% range, and the method that produced it. */
    public record Param(Double value, Double lo, Double hi, String method) {}

    /** A core-collapse supernova candidate from GET /risk. */
    public record Risk(String sourceId, String name, Double distancePc, double mass, double massLo, double massHi,
                       String phaseName, double lifeUsed, double timeLeftYr, double timeLeftLo, double timeLeftHi) {}

    /** A ZTF transient classified by python/amateurastro/transients.py (GET /transients). */
    public record Transient(String oid, Double ra, Double dec, Double firstMjd, Double lastMjd, Integer nDet,
                            Double peakMag, String cls, Double prob, Map<String, Double> probs,
                            String alerceClass, Double alerceProb) {}

    public record FetchResult(String sourceId, String note) {}

    /** The API answered with an error; message is its "detail" text. */
    public static final class ApiException extends RuntimeException {
        public ApiException(String message) { super(message); }
    }

    static final Gson GSON = new GsonBuilder()
            .setFieldNamingPolicy(FieldNamingPolicy.LOWER_CASE_WITH_UNDERSCORES).create();

    // HTTP/1.1: the local Python server doesn't speak HTTP/2, and the upgrade attempt only produces warnings
    private final HttpClient http = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)
            .connectTimeout(Duration.ofSeconds(3)).build();
    private final String base;

    public Api(String base) { this.base = base; }

    public CompletableFuture<JsonObject> health() { return send("GET", "/health", JsonObject.class); }

    public CompletableFuture<List<Star>> stars(double maxPc, int limit) {
        return send("GET", "/stars?max_pc=" + maxPc + "&limit=" + limit, new TypeToken<List<Star>>() {}.getType());
    }

    public CompletableFuture<List<Risk>> risk(int limit) {
        return send("GET", "/risk?limit=" + limit, new TypeToken<List<Risk>>() {}.getType());
    }

    public CompletableFuture<List<Transient>> transients(double days) {
        return send("GET", "/transients?days=" + days, new TypeToken<List<Transient>>() {}.getType());
    }

    public CompletableFuture<Star> star(String sourceId) { return send("GET", "/stars/" + sourceId, Star.class); }

    public CompletableFuture<List<State>> simulate(String sourceId, double spanYr, int steps) {
        return send("GET", "/stars/" + sourceId + "/simulate?span_yr=" + spanYr + "&steps=" + steps,
                new TypeToken<List<State>>() {}.getType());
    }

    public CompletableFuture<FetchResult> fetchName(String name) {
        return send("POST", "/fetch/name?name=" + URLEncoder.encode(name, StandardCharsets.UTF_8), FetchResult.class);
    }

    public CompletableFuture<JsonObject> fetchNearby(double maxPc) {
        return send("POST", "/fetch/nearby?max_pc=" + maxPc, JsonObject.class);
    }

    private <T> CompletableFuture<T> send(String method, String path, Type type) {
        HttpRequest req = HttpRequest.newBuilder(URI.create(base + path))
                .timeout(Duration.ofMinutes(5))  // /fetch/* queries Gaia and can take a while
                .method(method, HttpRequest.BodyPublishers.noBody()).build();
        return http.sendAsync(req, HttpResponse.BodyHandlers.ofString()).thenApply(r -> {
            if (r.statusCode() >= 400) throw new ApiException(errorDetail(r.body(), r.statusCode()));
            return GSON.<T>fromJson(r.body(), type);
        });
    }

    static String errorDetail(String body, int status) {
        try {
            JsonObject o = GSON.fromJson(body, JsonObject.class);
            if (o != null && o.has("detail")) return o.get("detail").toString().replaceAll("^\"|\"$", "");
        } catch (RuntimeException ignored) {
            // not JSON (e.g. a plain 500 page): fall through
        }
        return "HTTP " + status;
    }
}
