package lab.astro;

import javafx.scene.AmbientLight;
import javafx.scene.Group;
import javafx.scene.PerspectiveCamera;
import javafx.scene.SceneAntialiasing;
import javafx.scene.SubScene;
import javafx.scene.layout.Pane;
import javafx.scene.paint.Color;
import javafx.scene.paint.PhongMaterial;
import javafx.scene.shape.Sphere;
import javafx.scene.transform.Rotate;
import lab.astro.Api.Star;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

/** 3D map of the cached stars around the Sun. Drag to rotate, scroll to zoom, click a star to select it. */
public final class StarMap3D extends Pane {
    private final Group world = new Group();
    private final Group starGroup = new Group();
    private final Rotate rotX = new Rotate(-20, Rotate.X_AXIS);
    private final Rotate rotY = new Rotate(30, Rotate.Y_AXIS);
    private final PerspectiveCamera camera = new PerspectiveCamera(true);
    private final Map<String, Sphere> spheres = new HashMap<>();
    private Sphere selectedSphere;
    private Consumer<Star> onSelect = s -> {};
    private double lastX, lastY;

    public StarMap3D() {
        world.getTransforms().addAll(rotX, rotY);
        // Stars are light sources, so flat full-brightness lighting looks right (no shading).
        world.getChildren().addAll(starGroup, new AmbientLight(Color.WHITE));

        camera.setNearClip(0.01);
        camera.setFarClip(100_000);
        camera.setTranslateZ(-60);

        SubScene sub = new SubScene(world, 100, 100, true, SceneAntialiasing.BALANCED);
        sub.setFill(Color.web("#05070d"));
        sub.setCamera(camera);
        sub.widthProperty().bind(widthProperty());
        sub.heightProperty().bind(heightProperty());
        getChildren().add(sub);

        sub.setOnMousePressed(e -> { lastX = e.getSceneX(); lastY = e.getSceneY(); });
        sub.setOnMouseDragged(e -> {
            rotY.setAngle(rotY.getAngle() + (e.getSceneX() - lastX) * 0.3);
            rotX.setAngle(Math.max(-90, Math.min(90, rotX.getAngle() - (e.getSceneY() - lastY) * 0.3)));
            lastX = e.getSceneX();
            lastY = e.getSceneY();
        });
        sub.setOnScroll(e -> {
            double z = camera.getTranslateZ() * (e.getDeltaY() > 0 ? 0.9 : 1.1);  // zoom in/out by 10%
            camera.setTranslateZ(Math.max(-100_000, Math.min(-0.5, z)));
        });
    }

    public void setOnSelect(Consumer<Star> f) { onSelect = f; }

    public void setStars(List<Star> stars) {
        starGroup.getChildren().clear();
        spheres.clear();
        selectedSphere = null;
        double maxD = stars.stream().filter(s -> s.distancePc() != null)
                .mapToDouble(Star::distancePc).max().orElse(10);
        double r = maxD / 150;  // star size scales with the field so it stays visible at any zoom

        Sphere sun = new Sphere(r * 2, 12);
        sun.setMaterial(new PhongMaterial(Color.GOLD));
        starGroup.getChildren().add(sun);

        for (Star s : stars) {
            if (s.x() == null) continue;
            Sphere sp = new Sphere(r, 8);  // 8 divisions: thousands of spheres stay fast
            sp.setMaterial(new PhongMaterial(s.teff() != null ? HrDiagram.starColor(s.teff()) : Color.GRAY));
            // Equatorial x,y,z -> screen: celestial north (z) points up (JavaFX y grows downward).
            sp.setTranslateX(s.x());
            sp.setTranslateY(-s.z());
            sp.setTranslateZ(s.y());
            sp.setUserData(s);
            sp.setOnMouseClicked(e -> { if (e.isStillSincePress()) onSelect.accept((Star) sp.getUserData()); });
            spheres.put(s.sourceId(), sp);
            starGroup.getChildren().add(sp);
        }
        camera.setTranslateZ(-2.5 * maxD);
    }

    public void setSelected(Star s) {
        if (selectedSphere != null) { selectedSphere.setScaleX(1); selectedSphere.setScaleY(1); selectedSphere.setScaleZ(1); }
        selectedSphere = s == null ? null : spheres.get(s.sourceId());
        if (selectedSphere != null) { selectedSphere.setScaleX(4); selectedSphere.setScaleY(4); selectedSphere.setScaleZ(4); }
    }
}
