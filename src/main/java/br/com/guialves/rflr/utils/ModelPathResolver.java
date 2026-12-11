package br.com.guialves.rflr.utils;

import ai.djl.Model;
import lombok.SneakyThrows;

import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Map;
import java.util.OptionalInt;
import java.util.regex.Pattern;

/**
 * Resolution of the pair {@code (directory, prefix)} that DJL needs to load a
 * model from the disk.
 *
 * <p>DJL does not load a file: it loads a <b>folder</b> and a <b>prefix</b>, and
 * it builds the name of the parameters file itself. In DJL 0.40 the name is
 * {@code <prefix>-<epoch>.params} and the epoch is discovered from the files
 * that are already in the folder:</p>
 *
 * <pre>{@code
 * // ai/djl/util/Utils.java:264
 * final Pattern pattern = Pattern.compile(Pattern.quote(modelName) + "-(\\d{4}).params");
 *
 * // ai/djl/BaseModel.java:357
 * return modelDir.resolve(String.format(Locale.ROOT, "%s-%04d.params", prefix, epoch));
 * }</pre>
 *
 * <p>So the prefix that DJL expects is the <b>base name</b> of the model, with
 * neither the epoch nor the extension:</p>
 *
 * <pre>{@code
 * file on disk                          folder                prefix
 * ------------------------------------  --------------------  ---------------------
 * carla/CarlaEnv_1234_rainbow-0000.params   carla/            CarlaEnv_1234_rainbow
 * }</pre>
 *
 * <p>Three shapes of prefix are accepted, because three shapes of prefix reach
 * the networks:</p>
 * <ul>
 *   <li>a plain name, {@code CarlaEnv_1234_rainbow}: the folder is the one of
 *       the run and DJL picks the highest epoch;</li>
 *   <li>a name with the epoch, {@code CarlaEnv_1234_rainbow-0000}: the folder
 *       is the one of the run and <b>that</b> epoch is loaded;</li>
 *   <li>an absolute path, with or without the epoch and the extension,
 *       {@code C:\models\rainbow\CarlaEnv_1234_rainbow-0000.params}: the folder
 *       is the one of the file and the epoch is the one of the file.</li>
 * </ul>
 *
 * <p>The absolute path is the one that used to break: the prefix was handed to
 * DJL as it was, so DJL looked for {@code <absolute path>-0000.params} in the
 * folder of the run and found nothing.</p>
 *
 * @see br.com.guialves.rflr.utils.ModelFileNames
 */
public final class ModelPathResolver {

    /**
     * The extensions of the files DJL may write next to the parameters file.
     * They are stripped from the prefix, because DJL appends its own extension
     * to the name it builds.
     */
    private static final Pattern MODEL_EXTENSION = Pattern.compile("(?i)\\.(params|pt|pth|onnx|mkldnn|engine|tflite)$");

    /**
     * The epoch suffix that DJL appends to the name of the model.
     */
    private static final Pattern EPOCH_SUFFIX = Pattern.compile("-(\\d{4})$");

    private ModelPathResolver() {
        throw new IllegalStateException("No ModelPathResolver!");
    }

    /**
     * The place a model is loaded from: the folder that holds the files of the
     * model and the prefix that DJL uses to build their names.
     *
     * @param directory the folder that holds the files of the model
     * @param prefix    the base name of the model, without epoch nor extension
     * @param epoch     the epoch to load, empty to let DJL pick the highest one
     */
    public record Location(Path directory, String prefix, OptionalInt epoch) {

        public Location {
            if (null == directory) {
                throw new IllegalArgumentException("The directory of the model cannot be null!");
            }
            if (null == prefix || prefix.isBlank()) {
                throw new IllegalArgumentException("The prefix of the model cannot be empty!");
            }
        }

        /**
         * @return the prefix, as DJL expects it
         */
        public String prefix() {
            return prefix;
        }
    }

    /**
     * Resolves the prefix of a model into the folder and the name that DJL
     * expects.
     *
     * @param modelPath the folder of the run, the one the model was saved into
     * @param prefix    the prefix of the model, in any of the three accepted shapes
     * @return the location of the model
     * @throws IllegalArgumentException when the prefix is empty or carries no name
     */
    public static Location resolve(Path modelPath, String prefix) {
        if (null == prefix || prefix.isBlank()) {
            throw new IllegalArgumentException("The prefix of the model cannot be empty!");
        }

        Path directory;
        String fileName;

        var candidate = Paths.get(prefix);
        boolean isPath = candidate.isAbsolute() || null != candidate.getParent();
        if (isPath) {
            var absolute = candidate.isAbsolute()
                    ? candidate
                    : (null == modelPath ? Paths.get(".") : modelPath).resolve(candidate);
            directory = null == absolute.getParent() ? absolute : absolute.getParent();
            fileName = absolute.getFileName().toString();
        } else {
            directory = modelPath;
            fileName = prefix;
        }

        if (null == directory) {
            throw new IllegalArgumentException(
                    "The prefix %s has no folder and the run has no path either!".formatted(prefix));
        }

        // DJL appends the extension itself, so it must not be part of the prefix.
        fileName = MODEL_EXTENSION.matcher(fileName).replaceAll("");

        // The epoch is part of the name of the file, but not of the prefix.
        var epoch = OptionalInt.empty();
        var epochMatcher = EPOCH_SUFFIX.matcher(fileName);
        if (epochMatcher.find()) {
            epoch = OptionalInt.of(Integer.parseInt(epochMatcher.group(1)));
            fileName = epochMatcher.replaceFirst("");
        }

        if (fileName.isBlank()) {
            throw new IllegalArgumentException(
                    "The prefix %s does not carry the name of the model!".formatted(prefix));
        }

        return new Location(directory.toAbsolutePath().normalize(), fileName, epoch);
    }

    /**
     * Loads a model from the disk, whatever the shape of its prefix.
     *
     * <p>This is the call the networks use, so that a model saved in one folder
     * can be loaded from another one, and from an absolute path.</p>
     *
     * @param model     the model to load
     * @param modelPath the folder of the run, the one the model was saved into
     * @param prefix    the prefix of the model, in any of the three accepted shapes
     * @throws IOException when the model cannot be read
     */
    @SneakyThrows
    public static void load(Model model, Path modelPath, String prefix) throws IOException {
        var location = resolve(modelPath, prefix);
        if (location.epoch().isPresent()) {
            model.load(location.directory(), location.prefix(),
                    Map.of("epoch", location.epoch().getAsInt()));
        } else {
            model.load(location.directory(), location.prefix());
        }
    }
}
