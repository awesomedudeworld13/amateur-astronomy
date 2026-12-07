package lab.astro;

import javafx.scene.canvas.Canvas;
import javafx.scene.canvas.GraphicsContext;
import javafx.scene.layout.Pane;
import javafx.scene.paint.Color;
import javafx.scene.text.Font;
import javafx.scene.text.TextAlignment;
import lab.astro.Api.Star;
import lab.astro.Api.State;

import java.util.List;
import java.util.function.Consumer;

/** Hertzsprung-Russell diagram: temperature (hot on the LEFT, astronomy convention) vs luminosity, log-log. */
public final class HrDiagram extends Pane {
    static final double LOG_T_HOT = 4.7, LOG_T_COOL = 3.3;  // 50,000 K .. 2,000 K
    static final double LOG_L_MIN = -5, LOG_L_MAX = 6.5;
    private static final double PAD_L = 70, PAD_R = 20, PAD_T = 20, PAD_B = 50;
    private static final double LOG_T_SUN = Math.log10(5772);

    private final Canvas canvas = new Canvas();
    private List<Star> stars = List.of();
    private Star selected;
    private List<State> track = List.of();
    private int trackIndex = -1;
    private Consumer<Star> onSelect = s -> {};

    public HrDiagram() {
        getChildren().add(canvas);
        canvas.widthProperty().bind(widthProperty());
        canvas.heightProperty().bind(heightProperty());
        canvas.widthProperty().addListener(o -> redraw());
        canvas.heightProperty().addListener(o -> redraw());
        canvas.setOnMouseClicked(e -> pick(e.getX(), e.getY()));
    }

    public void setOnSelect(Consumer<Star> f) { onSelect = f; }
    public void setStars(List<Star> s) { stars = s.stream().filter(Star::onHrDiagram).toList(); redraw(); }
    public void setSelected(Star s) { selected = s; redraw(); }
    public void setTrack(List<State> t) { track = t; trackIndex = t.isEmpty() ? -1 : 0; redraw(); }
    public void setTrackIndex(int i) { trackIndex = i; redraw(); }

    // ---- coordinate mapping (static so it can be unit tested) ----
    static double xOf(double logTeff, double width) {
        return PAD_L + (LOG_T_HOT - logTeff) / (LOG_T_HOT - LOG_T_COOL) * (width - PAD_L - PAD_R);
    }

    static double yOf(double logL, double height) {
        return PAD_T + (LOG_L_MAX - logL) / (LOG_L_MAX - LOG_L_MIN) * (height - PAD_T - PAD_B);
    }

    /** Approximate colour of a black body at this temperature (Tanner Helland's fit). */
    static Color starColor(double teffK) {
        double t = teffK / 100.0;
        double r = t <= 66 ? 255 : 329.698727446 * Math.pow(t - 60, -0.1332047592);
        double g = t <= 66 ? 99.4708025861 * Math.log(t) - 161.1195681661
                           : 288.1221695283 * Math.pow(t - 60, -0.0755148492);
        double b = t >= 66 ? 255 : t <= 19 ? 0 : 138.5177312231 * Math.log(t - 10) - 305.0447927307;
        return Color.rgb(clamp(r), clamp(g), clamp(b));
    }

    private static int clamp(double v) { return (int) Math.max(0, Math.min(255, v)); }

    private void redraw() {
        double w = canvas.getWidth(), h = canvas.getHeight();
        if (w <= 0 || h <= 0) return;
        GraphicsContext g = canvas.getGraphicsContext2D();
        g.setFill(Color.web("#0b0f1a"));
        g.fillRect(0, 0, w, h);
        drawAxes(g, w, h);

        for (Star s : stars) dot(g, s, w, h, 2.5);

        // Sun for reference
        double sx = xOf(LOG_T_SUN, w), sy = yOf(0, h);
        g.setStroke(Color.GOLD);
        g.strokeOval(sx - 5, sy - 5, 10, 10);
        g.setFill(Color.GOLD);
        g.fillText("Sun", sx + 8, sy + 4);

        if (selected != null && selected.onHrDiagram()) {
            double x = xOf(Math.log10(selected.teff()), w), y = yOf(Math.log10(selected.lum()), h);
            dot(g, selected, w, h, 3.5);
            g.setStroke(Color.WHITE);
            g.setLineWidth(2);
            g.strokeOval(x - 8, y - 8, 16, 16);
            g.setLineWidth(1);
        }

        if (!track.isEmpty()) {
            g.setStroke(Color.CYAN);
            g.setLineWidth(1.5);
            g.beginPath();
            for (int i = 0; i < track.size(); i++) {
                State st = track.get(i);
                double x = xOf(st.logTeff(), w), y = yOf(st.logL(), h);
                if (i == 0) g.moveTo(x, y); else g.lineTo(x, y);
            }
            g.stroke();
            g.setLineWidth(1);
            if (trackIndex >= 0) {
                State st = track.get(trackIndex);
                double x = xOf(st.logTeff(), w), y = yOf(st.logL(), h);
                g.setFill(starColor(st.teff()));
                g.fillOval(x - 7, y - 7, 14, 14);
                g.setStroke(Color.CYAN);
                g.strokeOval(x - 9, y - 9, 18, 18);
            }
        }
    }

    private void dot(GraphicsContext g, Star s, double w, double h, double r) {
        double x = xOf(Math.log10(s.teff()), w), y = yOf(Math.log10(s.lum()), h);
        g.setFill(starColor(s.teff()));
        g.fillOval(x - r, y - r, 2 * r, 2 * r);
    }

    private void drawAxes(GraphicsContext g, double w, double h) {
        g.setFont(Font.font(11));
        g.setLineWidth(1);
        double left = PAD_L, right = w - PAD_R, top = PAD_T, bottom = h - PAD_B;
        g.setTextAlign(TextAlignment.CENTER);
        for (int t : new int[]{40000, 20000, 10000, 6000, 4000, 3000}) {
            double x = xOf(Math.log10(t), w);
            g.setStroke(Color.web("#1c2438"));
            g.strokeLine(x, top, x, bottom);
            g.setFill(Color.LIGHTGRAY);
            g.fillText(String.format("%,d", t), x, bottom + 16);
        }
        g.setTextAlign(TextAlignment.RIGHT);
        for (int k = -4; k <= 6; k += 2) {
            double y = yOf(k, h);
            g.setStroke(Color.web("#1c2438"));
            g.strokeLine(left, y, right, y);
            g.setFill(Color.LIGHTGRAY);
            g.fillText("10^" + k, left - 6, y + 4);
        }
        g.setStroke(Color.GRAY);
        g.strokeRect(left, top, right - left, bottom - top);
        g.setTextAlign(TextAlignment.CENTER);
        g.fillText("Surface temperature (K)  - hotter is left", (left + right) / 2, h - 12);
        g.save();
        g.translate(16, (top + bottom) / 2);
        g.rotate(-90);
        g.fillText("Luminosity (Suns)", 0, 0);
        g.restore();
        g.setTextAlign(TextAlignment.LEFT);
    }

    private void pick(double mx, double my) {
        double w = canvas.getWidth(), h = canvas.getHeight();
        Star best = null;
        double bestD = 8 * 8;  // must click within 8 px
        for (Star s : stars) {
            double dx = xOf(Math.log10(s.teff()), w) - mx, dy = yOf(Math.log10(s.lum()), h) - my;
            if (dx * dx + dy * dy < bestD) { bestD = dx * dx + dy * dy; best = s; }
        }
        if (best != null) onSelect.accept(best);
    }
}
