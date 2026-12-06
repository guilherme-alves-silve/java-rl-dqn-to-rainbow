package br.com.guialves.rflr.utils;

import static java.lang.System.getProperty;

public class PropUtils {

    private PropUtils() {
        throw new IllegalStateException("No PropUtils!");
    }

    public static int getIntProp(String key, String defaultValue) {
        return Integer.parseInt(System.getProperty(key, defaultValue));
    }

    public static boolean getBoolProp(String key, String defaultValue) {
        return Boolean.parseBoolean(System.getProperty(key, defaultValue));
    }

    public static boolean getBoolProp(String key) {
        return getBoolProp(key, "true");
    }

    public static float getFloatProp(String key, float defaultValue) {
        var raw = getProperty(key);
        if (raw == null || raw.isBlank()) {
            return defaultValue;
        }

        return Float.parseFloat(raw);
    }
}
