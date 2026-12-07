package lab.astro;

import javafx.application.Application;

/**
 * Entry point. JavaFX refuses to start when the main class itself extends Application and
 * JavaFX is on the classpath (not the module path), so this plain class launches MainApp.
 */
public final class Launcher {
    public static void main(String[] args) {
        Application.launch(MainApp.class, args);
    }
}
