package br.com.guialves.rflr.gymnasium4j;

import br.com.guialves.rflr.gymnasium4j.wrappers.IWrapper;
import lombok.NonNull;
import lombok.SneakyThrows;
import lombok.extern.slf4j.Slf4j;

import java.util.*;

import org.apache.commons.text.StringSubstitutor;

import static java.util.stream.Collectors.joining;

@Slf4j
public class Gym {

    @SneakyThrows
    public static IEnv make(@NonNull String name) {
        return builder()
                .envName(name)
                .build();
    }

    public static EnvBuilder builder() {
        return new EnvBuilder();
    }

    public static PyMap builderMap() {
        return new PyMap();
    }

    public static sealed class EnvBuilder permits VectorGym.VectorEnvBuilder {

        /**
         * Indentation (in spaces) applied to the multi-line blocks of the generated
         * Python script, so that they stay inside the {@code if __name__ == "__main__":}
         * block.
         */
        protected static final int N_INDENT = 2;

        protected final String varEnvCode;
        protected final List<String> importLibs;
        protected final List<String> functionDefinitions;
        protected final List<IWrapper> wrappers;
        protected String envName;
        protected PyMap params;

        protected EnvBuilder() {
            this.varEnvCode = UUID.randomUUID().toString().replace("-", "");
            this.importLibs = new ArrayList<>(1);
            this.importLibs.add("gymnasium as gym");
            this.functionDefinitions = new ArrayList<>(1);
            this.functionDefinitions.add("""
            def make_env(idx: int, env_wrappers: tuple[str, dict]):
                def _init():
                    ${importLibsPy}
                    ${importPy}
                    env_name, wrappers = env_wrappers
                    env = gym.make(id=env_name, render_mode='rgb_array')
                    for wrapper, wrapper_params in wrappers:
                        params = dict(wrapper_params)
                        if 'video_folder' in wrapper_params:
                            params['video_folder'] = f"{params['video_folder']}/{env_name}-{idx}"
                        env = wrapper(env, **params)
                    return env
                return _init
            """);
            this.wrappers = new ArrayList<>();
            this.params = new PyMap();
        }

        public EnvBuilder envName(@NonNull String envName) {
            this.envName = envName;
            return this;
        }

        public EnvBuilder importLib(@NonNull String lib) {
            this.importLibs.add(lib);
            return this;
        }

        public EnvBuilder params(@NonNull PyMap params) {
            this.params = params;
            return this;
        }

        public EnvBuilder add(@NonNull IWrapper wrapper) {
            wrappers.add(wrapper);
            return this;
        }

        public EnvBuilder add(@NonNull IWrapper... wrappersArray) {
            Arrays.stream(wrappersArray).forEach(this::add);
            return this;
        }

        /**
         * Generates the Python script that creates the environment.
         * <p>
         * The script is assembled with {@link StringSubstitutor}: the template declares
         * the blocks as {@code ${...}} placeholders and every block is substituted
         * already indented, so the result is valid Python.
         * </p>
         * <p>
         * The imports are placed twice on purpose: once at module level, for the
         * process that creates the environment, and once inside {@code _init()}, for
         * the worker processes spawned by {@code AsyncVectorEnv} — a worker is a brand-new
         * interpreter that does not inherit the parent's registry.
         * </p>
         *
         * @return the Python script
         */
        protected String generatePyEnvScript() {
            var params = new HashMap<String, String>();
            var envVarsPy = generateEnvVarsPy();
            var importLibsPy = generateImportLibsPy();
            var functionDefinitionsCode = generateFunctionDefinitions();
            var makeCall = generateMakeCall();
            params.put("envVarsPy", envVarsPy);
            params.put("importLibsPy", importLibsPy);
            params.put("functionDefinitionsCode", functionDefinitionsCode.indent(N_INDENT));
            params.put("makeCallBlock", StringSubstitutor.replace("env_${varEnvCode} = ${makeCall}",
                    Map.of("varEnvCode", varEnvCode,
                            "makeCall", makeCall)).indent(N_INDENT));
            if (wrappers.isEmpty()) {
                params.put("importPy", "");
                var template = """
                ${envVarsPy}
                ${importLibsPy}
                if __name__ == "__main__":
                ${functionDefinitionsCode}
                ${makeCallBlock}
                """;

                return StringSubstitutor.replace(template, params);
            }

            var importPy = generateImportFromPy();
            params.put("importPy", importPy);
            params.put("wrappedEnvPy", generateWrappedEnvPy().indent(N_INDENT));

            var template = """
            ${envVarsPy}
            ${importLibsPy}
            ${importPy}
            if __name__ == "__main__":
            ${functionDefinitionsCode}
            ${makeCallBlock}
            ${wrappedEnvPy}
            """;

            return StringSubstitutor.replace(template, params);
        }

        /**
         * The Python code that configures the process-wide environment variables
         * <b>before</b> any library that spawns a thread pool is imported.
         *
         * <p>Every worker of the {@code AsyncVectorEnv} is a brand-new interpreter that
         * imports NumPy, and NumPy is linked against OpenBLAS, which reserves a
         * ~32 MiB buffer <b>per thread</b>. With the 24 logical CPUs of the host, each
         * worker commits ~750 MiB just to emulate Atari: with 64 workers that is
         * ~48 GB of commit charge, enough to exhaust the commit limit of the machine
         * (RAM + page file) and to abort the training with a
         * {@code numpy._ArrayMemoryError}. One BLAS thread per worker is enough for
         * an emulator.</p>
         *
         * <p>{@code setdefault} is used, so an explicit configuration of the
         * environment still wins. The workers inherit the variables of the parent
         * process, so setting them in the script that creates the environment is
         * enough.</p>
         *
         * @return the Python code that sets the environment variables
         */
        protected String generateEnvVarsPy() {
            return """
            import os
            os.environ['OPENBLAS_NUM_THREADS'] = '1'
            os.environ['OMP_NUM_THREADS'] = '1'
            os.environ['MKL_NUM_THREADS'] = '1'
            """.stripIndent();
        }

        protected String generateFunctionDefinitions() {
            return String.join("\n", functionDefinitions);
        }

        protected String generateMakeCall() {
            if (params.isEmpty()) {
                return "gym.make('%s', render_mode='rgb_array')".formatted(envName);
            }

            return "gym.make('%s', render_mode='rgb_array', %s)".formatted(
                    envName, params.toPyKwargs());
        }

        protected String generateImportLibsPy() {
            return importLibs.stream()
                    .collect(joining(", ", "import ", ""));
        }

        protected String generateImportFromPy() {
            return wrappers.stream()
                    .map(wrapper -> wrapper.getClass().getSimpleName())
                    .collect(joining(", ", "from gymnasium.wrappers import ", ""));
        }

        protected String generateWrappedEnvPy() {
            var varName = "env_" + varEnvCode;
            var builder = new StringBuilder();
            wrappers.forEach(wrapper -> builder.append(varName)
                    .append(" = ")
                    .append(wrapper.pyToStr(varName))
                    .append(System.lineSeparator()));
            return builder.toString();
        }

        public Env build() {
            return new Env(varEnvCode, envName, generatePyEnvScript());
        }
    }

    /**
     * Builder for Python keyword arguments (kwargs) used in gym.make()
     * Example: PyMap with domain_randomize=True, continuous=False
     * becomes: domain_randomize=True, continuous=False
     */
    public static final class PyMap {

        private final Map<String, String> params;

        /**
         * Use the builderMap() method instead.
         */
        private PyMap() {
            this.params = new LinkedHashMap<>();
        }

        /**
         * Add a parameter with its value
         * @param key parameter name
         * @param value parameter value (will be used as-is in Python)
         * @return this builder for chaining
         */
        public PyMap put(@NonNull String key,
                         @NonNull String value) {
            params.put(key, value);
            return this;
        }

        /**
         * Add a boolean parameter
         * @param key parameter name
         * @param value boolean value (converted to Python True/False)
         * @return this builder for chaining
         */
        public PyMap put(@NonNull String key,
                         boolean value) {
            params.put(key, value ? "True" : "False");
            return this;
        }

        /**
         * Add an integer parameter
         * @param key parameter name
         * @param value integer value
         * @return this builder for chaining
         */
        public PyMap put(@NonNull String key,
                         int value) {
            params.put(key, String.valueOf(value));
            return this;
        }

        /**
         * Add a double parameter
         * @param key parameter name
         * @param value double value
         * @return this builder for chaining
         */
        public PyMap put(@NonNull String key,
                         double value) {
            params.put(key, String.valueOf(value));
            return this;
        }

        /**
         * Add a string parameter (will be quoted in Python)
         * @param key parameter name
         * @param value string value
         * @return this builder for chaining
         */
        public PyMap putStr(@NonNull String key,
                            @NonNull String value) {
            params.put(key, "'" + value + "'");
            return this;
        }

        /**
         * Check if map is empty
         * @return true if no parameters have been added
         */
        public boolean isEmpty() {
            return params.isEmpty();
        }

        /**
         * Get number of parameters
         * @return parameter count
         */
        public int size() {
            return params.size();
        }

        /**
         * Convert to Python kwargs string format
         * Example: "domain_randomize=True, continuous=False"
         * @return Python kwargs string
         */
        public String toPyKwargs() {
            return params.entrySet()
                    .stream()
                    .map(entry -> entry.getKey() + "=" + entry.getValue())
                    .collect(joining(", "));
        }

        /**
         * Convert to Python dict string format
         * Example: "{'domain_randomize': True, 'continuous': False}"
         * @return Python dict string
         */
        public String toPyDict() {
            return params.entrySet()
                    .stream()
                    .map(entry -> "'" + entry.getKey() + "': " + entry.getValue())
                    .collect(joining(", ", "{", "}"));
        }

        @Override
        public String toString() {
            return toPyKwargs();
        }
    }
}
