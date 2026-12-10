package lab.astro;

import javafx.animation.KeyFrame;
import javafx.animation.Timeline;
import javafx.application.Application;
import javafx.application.Platform;
import javafx.beans.property.ReadOnlyObjectWrapper;
import javafx.collections.FXCollections;
import javafx.geometry.Insets;
import javafx.geometry.Rectangle2D;
import javafx.stage.Screen;
import javafx.scene.Scene;
import javafx.scene.Node;
import javafx.scene.control.*;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.VBox;
import javafx.stage.Stage;
import javafx.util.Duration;
import lab.astro.Api.Planet;
import lab.astro.Api.Star;
import lab.astro.Api.State;

import java.net.ConnectException;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CompletionException;
import java.util.function.BiConsumer;
import java.util.function.Function;

public final class MainApp extends Application {

    /** A simulation length choice; years < 0 means "until the end of the star's track". */
    record Span(String label, double years) {
        @Override public String toString() { return label; }
    }

    private static final int SIM_STEPS = 300;

    private final Api api = new Api(System.getProperty("api", "http://127.0.0.1:8000"));
    private final TableView<Star> table = new TableView<>();
    private final HrDiagram hr = new HrDiagram();
    private final StarMap3D map = new StarMap3D();
    private final Label status = new Label("Connecting to the API...");
    private final VBox details = new VBox(8);
    private final TextField maxPc = new TextField("20");
    private final TextField search = new TextField();

    private final ComboBox<Span> span = new ComboBox<>(FXCollections.observableArrayList(
            new Span("+1 Myr", 1e6), new Span("+100 Myr", 1e8), new Span("+1 Gyr", 1e9),
            new Span("Until end of life", -1)));
    private final Button simulateBtn = new Button("Simulate");
    private final Slider timeSlider = new Slider(0, 1, 0);
    private final Button playBtn = new Button("Play");
    private final Label simLabel = new Label();
    private final Timeline player = new Timeline(new KeyFrame(Duration.millis(30), e -> step()));

    private Star current;
    private List<State> track = List.of();

    @Override
    public void start(Stage stage) {
        span.getSelectionModel().selectFirst();
        player.setCycleCount(Timeline.INDEFINITE);
        simulateBtn.setOnAction(e -> simulate());
        playBtn.setOnAction(e -> togglePlay());
        timeSlider.valueProperty().addListener((o, a, b) -> showFrame(b.intValue()));
        timeSlider.setDisable(true);
        playBtn.setDisable(true);
        simLabel.setWrapText(true);

        hr.setOnSelect(s -> select(s.sourceId()));
        map.setOnSelect(s -> select(s.sourceId()));
        buildTable();

        Tab riskTab = new Tab("Supernova risk", riskPane());
        riskTab.setOnSelectionChanged(e -> { if (riskTab.isSelected()) loadRisk(); });
        Tab trTab = new Tab("Live transients", transientsPane());
        trTab.setOnSelectionChanged(e -> { if (trTab.isSelected()) loadTransients(); });
        TabPane tabs = new TabPane(new Tab("HR diagram", hr), new Tab("3D map (parsecs)", map), riskTab, trTab);
        tabs.setTabClosingPolicy(TabPane.TabClosingPolicy.UNAVAILABLE);

        ScrollPane right = new ScrollPane(details);
        right.setFitToWidth(true);
        details.setPadding(new Insets(10));
        details.getChildren().add(wrapped("Pick a star in the table, the HR diagram or the 3D map."));

        // Draggable dividers: on a small screen, drag them to give the diagram more room.
        SplitPane panes = new SplitPane(table, tabs, right);
        panes.setDividerPositions(0.26, 0.74);
        SplitPane.setResizableWithParent(table, false);  // window resizes go to the diagram
        SplitPane.setResizableWithParent(right, false);
        BorderPane root = new BorderPane(panes, toolbar(), null, status, null);
        BorderPane.setMargin(status, new Insets(4, 8, 4, 8));
        table.setMinWidth(150);
        right.setMinWidth(200);

        // Fit the screen: 85% of the usable area (excludes the taskbar), centered. A fixed size
        // was bigger than the screen at 150% display scaling and covered the taskbar.
        Rectangle2D screen = Screen.getPrimary().getVisualBounds();
        stage.setTitle("amateurastro");
        stage.setScene(new Scene(root, screen.getWidth() * 0.85, screen.getHeight() * 0.85));
        stage.setMinWidth(900);
        stage.setMinHeight(600);
        stage.show();
        stage.centerOnScreen();

        api.health().whenComplete(ui((h, err) -> {
            if (err == null) loadStars(); else showError(err);
        }));
    }

    private ToolBar toolbar() {
        maxPc.setPrefColumnCount(4);
        Button show = new Button("Show");
        show.setOnAction(e -> loadStars());
        Button download = new Button("Download from Gaia");
        download.setTooltip(new Tooltip("Fetch every Gaia star within this distance into the local cache"));
        download.setOnAction(e -> fetchNearby());
        search.setPromptText("Star name, e.g. Vega, Barnard's star");
        search.setPrefColumnCount(22);
        search.setOnAction(e -> findByName());
        Button find = new Button("Find");
        find.setOnAction(e -> findByName());
        return new ToolBar(new Label("Within (pc):"), maxPc, show, download, new Separator(), search, find);
    }

    private void buildTable() {
        TableColumn<Star, String> id = new TableColumn<>("Gaia DR3 id");
        id.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(c.getValue().sourceId()));
        id.setPrefWidth(135);
        table.getColumns().add(id);
        table.getColumns().add(numberColumn("pc", Star::distancePc, "%.2f"));
        table.getColumns().add(numberColumn("Teff K", Star::teff, "%.0f"));
        TableColumn<Star, Double> mass = numberColumn("Mass", Star::bestMass, "%.2f");
        mass.setCellFactory(c -> new TableCell<>() {  // "~" marks an ML estimate rather than a Gaia mass
            @Override protected void updateItem(Double v, boolean empty) {
                super.updateItem(v, empty);
                Star s = empty ? null : getTableRow().getItem();
                setText(v == null || s == null ? "" : (s.massIsEstimate() ? "~" : "") + String.format(Locale.US, "%.2f", v));
            }
        });
        table.getColumns().add(mass);
        table.setPlaceholder(new Label("No stars loaded"));
        // Columns share whatever width the pane has, so none get cut off when the pane is narrow.
        table.setColumnResizePolicy(TableView.CONSTRAINED_RESIZE_POLICY_ALL_COLUMNS);
        table.getSelectionModel().selectedItemProperty().addListener((o, a, s) -> {
            if (s != null && (current == null || !s.sourceId().equals(current.sourceId()))) select(s.sourceId());
        });
    }

    /** A sortable numeric column that shows blanks for missing values. */
    private static TableColumn<Star, Double> numberColumn(String title, Function<Star, Double> value, String fmt) {
        TableColumn<Star, Double> col = new TableColumn<>(title);
        col.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(value.apply(c.getValue())));
        col.setCellFactory(c -> new TableCell<>() {
            @Override protected void updateItem(Double v, boolean empty) {
                super.updateItem(v, empty);
                setText(empty || v == null ? "" : String.format(Locale.US, fmt, v));
            }
        });
        col.setPrefWidth(55);
        return col;
    }

    // ---------------------------------------------------------------- actions

    private void loadStars() {
        double pc = parsePc();
        if (pc <= 0) return;
        status.setText("Loading stars...");
        api.stars(pc, 50_000).whenComplete(ui((stars, err) -> {
            if (err != null) { showError(err); return; }
            table.setItems(FXCollections.observableArrayList(stars));
            hr.setStars(stars);
            map.setStars(stars);
            long onHr = stars.stream().filter(Star::onHrDiagram).count();
            status.setText(stars.size() + " stars within " + pc + " pc (" + onHr
                    + " have temperature and luminosity, so they're on the HR diagram)");
        }));
    }

    private void fetchNearby() {
        double pc = parsePc();
        if (pc <= 0) return;
        status.setText("Downloading Gaia stars within " + pc + " pc (can take a minute)...");
        api.fetchNearby(pc).whenComplete(ui((r, err) -> {
            if (err != null) showError(err); else loadStars();
        }));
    }

    private void findByName() {
        String name = search.getText().strip();
        if (name.isEmpty()) return;
        status.setText("Asking SIMBAD about " + name + "...");
        api.fetchName(name).whenComplete(ui((r, err) -> {
            if (err != null) { showError(err); return; }
            if (r.sourceId() == null) { status.setText(name + ": " + r.note()); return; }
            select(r.sourceId());
        }));
    }

    private final TableView<Api.Risk> riskTable = new TableView<>();

    private Node riskPane() {
        Label note = wrapped("Stars of 8+ solar masses, soonest core collapse first. Time left comes from where the star"
                + " sits on its evolution track; a red supergiant looks the same for its whole ~1 Myr helium-burning"
                + " stage, so its range is wide (Betelgeuse: models here ~1.4 Myr, some studies ~0.1 Myr).");
        note.setPadding(new Insets(6));
        TableColumn<Api.Risk, String> name = new TableColumn<>("Star");
        name.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(c.getValue().name()));
        TableColumn<Api.Risk, String> mass = new TableColumn<>("Mass");
        mass.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(fmt("%.1f", c.getValue().mass())));
        TableColumn<Api.Risk, String> phase = new TableColumn<>("Stage");
        phase.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(c.getValue().phaseName()));
        TableColumn<Api.Risk, String> used = new TableColumn<>("Life used");
        used.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(fmt("%.0f%%", 100 * c.getValue().lifeUsed())));
        TableColumn<Api.Risk, String> left = new TableColumn<>("Time left");
        left.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(formatYears(c.getValue().timeLeftYr()) + "  ("
                + formatYears(c.getValue().timeLeftLo()) + " - " + formatYears(c.getValue().timeLeftHi()) + ")"));
        TableColumn<Api.Risk, String> dist = new TableColumn<>("pc");
        dist.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(
                c.getValue().distancePc() == null ? "" : fmt("%.0f", c.getValue().distancePc())));
        riskTable.getColumns().addAll(List.of(name, mass, phase, used, left, dist));
        riskTable.setColumnResizePolicy(TableView.CONSTRAINED_RESIZE_POLICY_ALL_COLUMNS);
        riskTable.setPlaceholder(new Label("No candidates yet: run  python -m amateurastro.risk fetch  then  update"));
        riskTable.getSelectionModel().selectedItemProperty().addListener((o, a, r) -> {
            if (r != null) select(r.sourceId());
        });
        VBox box = new VBox(note, riskTable);
        VBox.setVgrow(riskTable, Priority.ALWAYS);
        return box;
    }

    private void loadRisk() {
        api.risk(200).whenComplete(ui((list, err) -> {
            if (err != null) { showError(err); return; }
            riskTable.getItems().setAll(list);
            status.setText(list.size() + " supernova candidates");
        }));
    }

    private final TableView<Api.Transient> trTable = new TableView<>();

    private Node transientsPane() {
        Label note = wrapped("New ZTF supernova candidates (last 30 days), typed from their light curves by our"
                + " classifier; ALeRCE's own guess alongside. Double-click a row to open its page on alerce.online."
                + " Refresh: python -m amateurastro.transients poll");
        note.setPadding(new Insets(6));
        double nowMjd = System.currentTimeMillis() / 86_400_000.0 + 40_587;  // Unix epoch = MJD 40587
        TableColumn<Api.Transient, String> oid = new TableColumn<>("ZTF object");
        oid.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(c.getValue().oid()));
        TableColumn<Api.Transient, String> cls = new TableColumn<>("Type (ours)");
        cls.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(c.getValue().cls() + fmt("  %.0f%%", 100 * c.getValue().prob())));
        TableColumn<Api.Transient, String> alerce = new TableColumn<>("ALeRCE");
        alerce.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(c.getValue().alerceClass() == null ? ""
                : c.getValue().alerceClass() + (c.getValue().alerceProb() == null ? "" : fmt("  %.0f%%", 100 * c.getValue().alerceProb()))));
        TableColumn<Api.Transient, String> peak = new TableColumn<>("Peak mag");
        peak.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(fmt("%.1f", c.getValue().peakMag())));
        TableColumn<Api.Transient, String> nDet = new TableColumn<>("Points");
        nDet.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(String.valueOf(c.getValue().nDet())));
        TableColumn<Api.Transient, String> age = new TableColumn<>("First seen");
        age.setCellValueFactory(c -> new ReadOnlyObjectWrapper<>(fmt("%.1f d ago", nowMjd - c.getValue().firstMjd())));
        trTable.getColumns().addAll(List.of(oid, cls, alerce, peak, nDet, age));
        trTable.setColumnResizePolicy(TableView.CONSTRAINED_RESIZE_POLICY_ALL_COLUMNS);
        trTable.setPlaceholder(new Label("Nothing yet: run  python -m amateurastro.transients poll"));
        trTable.setRowFactory(tv -> {
            TableRow<Api.Transient> row = new TableRow<>();
            row.setOnMouseClicked(e -> {
                if (e.getClickCount() == 2 && !row.isEmpty())
                    getHostServices().showDocument("https://alerce.online/object/" + row.getItem().oid());
            });
            return row;
        });
        VBox box = new VBox(note, trTable);
        VBox.setVgrow(trTable, Priority.ALWAYS);
        return box;
    }

    private void loadTransients() {
        api.transients(30).whenComplete(ui((list, err) -> {
            if (err != null) { showError(err); return; }
            trTable.getItems().setAll(list);
            status.setText(list.size() + " transients in the last 30 days");
        }));
    }

    private void select(String sourceId) {
        player.stop();
        api.star(sourceId).whenComplete(ui((s, err) -> {
            if (err != null) { showError(err); return; }
            current = s;
            track = List.of();
            hr.setTrack(track);
            hr.setSelected(s);
            map.setSelected(s);
            table.getItems().stream().filter(t -> t.sourceId().equals(s.sourceId())).findFirst()
                    .ifPresent(t -> { table.getSelectionModel().select(t); table.scrollTo(t); });
            showDetails(s);
            status.setText("Selected " + s.label());
        }));
    }

    private void simulate() {
        if (current == null || current.state() == null) return;
        Span sp = span.getValue();
        State now = current.state();
        double years = sp.years() < 0 ? now.lifetimeYr() - now.ageYr() : sp.years();
        if (years <= 0) { status.setText("This star is already past the end of its track."); return; }
        status.setText("Simulating " + formatYears(years) + "...");
        api.simulate(current.sourceId(), years, SIM_STEPS).whenComplete(ui((t, err) -> {
            if (err != null) { showError(err); return; }
            track = t;
            hr.setTrack(t);
            timeSlider.setMax(t.size() - 1);
            timeSlider.setValue(0);
            timeSlider.setDisable(false);
            playBtn.setDisable(false);
            showFrame(0);
            status.setText("Simulated " + formatYears(years) + " for " + current.label());
            togglePlay();
        }));
    }

    private void togglePlay() {
        if (player.getStatus() == javafx.animation.Animation.Status.RUNNING) {
            player.stop();
            playBtn.setText("Play");
        } else {
            if (timeSlider.getValue() >= timeSlider.getMax()) timeSlider.setValue(0);
            player.play();
            playBtn.setText("Pause");
        }
    }

    private void step() {
        if (timeSlider.getValue() < timeSlider.getMax()) timeSlider.setValue(timeSlider.getValue() + 1);
        else togglePlay();
    }

    private void showFrame(int i) {
        if (track.isEmpty()) return;
        hr.setTrackIndex(i);
        State st = track.get(i);
        State first = track.getFirst();
        simLabel.setText(String.format(Locale.US,
                "+%s  (age %s)%n%s%nTeff %,.0f K   L %.3g Suns   R %.3g Suns%nMass %.3f Suns%s",
                formatYears(st.ageYr() - first.ageYr()), formatYears(st.ageYr()), st.phaseName(),
                st.teff(), Math.pow(10, st.logL()), Math.pow(10, st.logR()), st.mass(),
                st.alive() ? "" : "\nEnd of track: core collapse (massive) / white dwarf (low mass)"));
    }

    // ---------------------------------------------------------------- details panel

    private void showDetails(Star s) {
        details.getChildren().clear();
        Label title = new Label(s.label());
        title.setStyle("-fx-font-size: 16px; -fx-font-weight: bold;");
        title.setWrapText(true);
        details.getChildren().add(title);
        if (s.simbad() != null)
            details.getChildren().add(new Label(s.simbad().otype() + "   " + s.simbad().spType()));

        GridPane g = new GridPane(10, 4);
        row(g, "Gaia DR3", s.sourceId());
        row(g, "Distance", s.distancePc() == null ? "unknown" : fmt("%.2f pc (%.1f light-years)", s.distancePc(), s.distancePc() * 3.2616));
        row(g, "Temperature", s.teff() == null ? "-" : fmt("%,.0f K", s.teff()));
        row(g, "Luminosity", s.lum() == null ? "-" : fmt("%.3g Suns", s.lum()));
        row(g, "Radius", s.radius() == null ? "-" : fmt("%.3g Suns", s.radius()));
        row(g, "Mass", s.mass() != null ? fmt("%.3f Suns", s.mass())
                : s.massEst() != null ? fmt("~%.2f Suns (%.2f-%.2f, estimated from colours)", s.massEst(), s.massEstLo(), s.massEstHi())
                : "-");
        row(g, "[Fe/H]", s.mh() == null ? "-" : fmt("%+.2f", s.mh()));
        details.getChildren().add(g);
        addComposition(s);

        details.getChildren().add(section("Life stage"));
        if (s.state() != null) {
            State st = s.state();
            details.getChildren().add(wrapped(String.format(Locale.US,
                    "%s, about %s old (model fit; main-sequence ages are very uncertain).%n"
                            + "Next: %s in %s.%nEnd: %s.%nModelled lifetime: %s.",
                    st.phaseName(), formatYears(st.ageYr()), st.nextPhaseName(),
                    formatYears(st.nextPhaseInYr()), st.fate(), formatYears(st.lifetimeYr()))));
            if (s.stateNote() != null) details.getChildren().add(wrapped(s.stateNote()));  // e.g. assumed age
        } else {
            details.getChildren().add(wrapped(s.stateNote()));
        }

        if (s.planets() != null && !s.planets().isEmpty()) {
            details.getChildren().add(section("Planets"));
            for (Planet p : s.planets())
                details.getChildren().add(new Label(p.plName()
                        + (p.plOrbsmax() == null ? "" : fmt("   %.3g AU", p.plOrbsmax()))
                        + (p.plRade() == null ? "" : fmt("   %.2f Earth radii", p.plRade()))));
        }

        details.getChildren().add(section("Simulation"));
        simulateBtn.setDisable(s.state() == null);
        timeSlider.setDisable(true);
        playBtn.setDisable(true);
        playBtn.setText("Play");
        simLabel.setText(s.state() == null ? "Needs a mass estimate first." : "");
        HBox controls = new HBox(6, span, simulateBtn, playBtn);
        HBox.setHgrow(timeSlider, Priority.ALWAYS);
        details.getChildren().addAll(controls, timeSlider, simLabel);
    }

    /** Chemistry from the star's spectrum (python/amateurastro/xp.py), if we have it. */
    private void addComposition(Star s) {
        if (s.params() == null) return;
        String[][] shown = {{"teff", "Temperature (spectrum)", "%,.0f K"}, {"logg", "Surface gravity log g", "%.2f"},
                {"mh", "Metals [M/H]", "%+.2f"}, {"alpham", "Alpha elements [α/M]", "%+.2f"},
                {"fe_h", "Iron [Fe/H]", "%+.2f"}, {"c_fe", "Carbon [C/Fe]", "%+.2f"}, {"n_fe", "Nitrogen [N/Fe]", "%+.2f"},
                {"mg_fe", "Magnesium [Mg/Fe]", "%+.2f"}, {"si_fe", "Silicon [Si/Fe]", "%+.2f"},
                {"ca_fe", "Calcium [Ca/Fe]", "%+.2f"}};
        GridPane g = new GridPane(10, 4);
        for (String[] k : shown) {
            List<Api.Param> ps = s.params().get(k[0]);
            if (ps == null) continue;
            for (Api.Param p : ps) {
                if (!"xp_mlp".equals(p.method()) || p.value() == null) continue;
                double err = (p.hi() - p.lo()) / 2;
                row(g, k[1], fmt(k[2], p.value()) + " ± " + fmt(k[2].replace("+", "").replace(",", ""), err));
            }
        }
        if (g.getChildren().isEmpty()) return;
        details.getChildren().add(section("Composition (from Gaia XP spectrum)"));
        details.getChildren().add(g);
        details.getChildren().add(wrapped("Estimated by a neural network trained on APOGEE. Gaia's spectra are low"
                + " resolution: [M/H] and [α/M] are measured; single elements are mostly inferred from them."));
    }

    private static void row(GridPane g, String k, String v) {
        int r = g.getRowCount();
        Label key = new Label(k);
        key.setStyle("-fx-text-fill: #666;");
        g.add(key, 0, r);
        g.add(new Label(v), 1, r);
    }

    private static Label section(String text) {
        Label l = new Label(text);
        l.setStyle("-fx-font-weight: bold; -fx-padding: 8 0 0 0;");
        return l;
    }

    private static Label wrapped(String text) {
        Label l = new Label(text);
        l.setWrapText(true);
        return l;
    }

    // ---------------------------------------------------------------- helpers

    private double parsePc() {
        try {
            double pc = Double.parseDouble(maxPc.getText().strip());
            if (pc > 0 && pc <= 5000) return pc;
        } catch (NumberFormatException ignored) {
            // fall through to the message
        }
        status.setText("Distance must be a number between 0 and 5000 pc.");
        return -1;
    }

    /** Runs an async result handler back on the JavaFX UI thread (UI may only be touched there). */
    private static <T> BiConsumer<T, Throwable> ui(BiConsumer<T, Throwable> f) {
        return (v, e) -> Platform.runLater(() -> f.accept(v, e));
    }

    private void showError(Throwable err) {
        Throwable e = err instanceof CompletionException && err.getCause() != null ? err.getCause() : err;
        if (e instanceof ConnectException || e.getCause() instanceof ConnectException)
            status.setText("Can't reach the local server. Open the app from Python instead: import amateurastro as amast; amast.app()");
        else
            status.setText("Error: " + e.getMessage());
    }

    private static String fmt(String f, Object... args) { return String.format(Locale.US, f, args); }

    /** 1234 -> "1.23 kyr", 4.6e9 -> "4.60 Gyr". */
    static String formatYears(double y) {
        double a = Math.abs(y);
        if (a >= 1e12) return fmt("%.3g Tyr", y / 1e12);  // trillion years: red dwarf lifetimes
        if (a >= 1e9) return fmt("%.3g Gyr", y / 1e9);
        if (a >= 1e6) return fmt("%.3g Myr", y / 1e6);
        if (a >= 1e3) return fmt("%.3g kyr", y / 1e3);
        return fmt("%.0f yr", y);
    }
}
