package br.com.guialves.rflr.gymnasium4j;

import br.com.guialves.rflr.gymnasium4j.wrappers.IWrapper;
import br.com.guialves.rflr.python.PythonRuntime;
import lombok.NonNull;
import lombok.SneakyThrows;
import lombok.extern.slf4j.Slf4j;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.apache.commons.text.StringSubstitutor;

import static java.util.stream.Collectors.joining;

/**
 * Creates the Gymnasium vector environment (Sync or Async) from Java.
 */
@Slf4j
public class VectorGym extends Gym {

    @SneakyThrows
    public static IEnv make(@NonNull String name) {
        log.warn("It's recommended to use makeSync or makeAsync instead!");
        return make(name, false, 1);
    }

    @SneakyThrows
    public static IEnv makeVec(@NonNull String name, boolean async, int numberOfEnvs) {
        return make(name, async, numberOfEnvs);
    }

    @SneakyThrows
    private static IEnv make(@NonNull String name, boolean async, int numberOfEnvs) {
        return builder()
                .envName(name)
                .numberOfEnvs(numberOfEnvs)
                .async(async)
                .build();
    }

    public static VectorEnvBuilder builder() {
        return new VectorEnvBuilder();
    }

    public static non-sealed class VectorEnvBuilder extends EnvBuilder {

        private boolean async;
        private int numberOfEnvs;
        private List<String> envsNames;
        private String functionToCall;

        protected VectorEnvBuilder() {
            this.numberOfEnvs = 1;
            this.functionToCall = "make_env";
        }

        @Override
        public VectorEnvBuilder envName(@NonNull String envName) {
            this.envName = envName;
            return envsNames(List.of(envName));
        }

        public VectorEnvBuilder numberOfEnvs(int numberOfEnvs) {
            if (numberOfEnvs <= 0) throw new IllegalArgumentException("numberOfEnvs must be greater than 0");
            this.numberOfEnvs = numberOfEnvs;
            return this;
        }

        public VectorEnvBuilder async(boolean async) {
            this.async = async;
            return this;
        }

        protected final void setFunctionToCall(@NonNull String functionToCall) {
            this.functionToCall = functionToCall;
        }

        public VectorEnvBuilder envsNames(@NonNull List<String> envsNames) {
            this.envsNames = envsNames;
            return this;
        }

        protected String generateWrappedEnvPy() {
            if (wrappers.isEmpty()) {
                return "env_params = [ ]";
            }

            var builder = new StringBuilder()
                    .append("env_params = [ ");
            for (int i = 0; i < wrappers.size() - 1; ++i) {
                appendWrapper(builder, wrappers.get(i)).append(", ");
            }
            appendWrapper(builder, wrappers.getLast());
            return builder.append(" ]").toString();
        }

        protected final StringBuilder appendWrapper(StringBuilder builder, IWrapper wrapper) {
            return builder.append("(")
                    .append(wrapper.getClass().getSimpleName())
                    .append(" , ")
                    .append(wrapper.pyKwargs())
                    .append(")");
        }

        protected String generateMakeCall() {
            var tupleEnvs = envsNames.stream()
                    .map("('%s', env_params)"::formatted)
                    .collect(joining(", "));
            var envsBuilding = "[%s(idx, env_wrappers) for env_wrappers in [%s] for idx in range(%d)]".formatted(
                    functionToCall, tupleEnvs, numberOfEnvs);
            var vectorType = async? "AsyncVectorEnv" : "SyncVectorEnv";
            if (params.isEmpty()) {
                return "gym.vector.%s(%s)".formatted(vectorType, envsBuilding);
            }

            return "gym.vector.%s(%s, %s)".formatted(
                    vectorType, envsBuilding, params.toPyKwargs());
        }

        protected String generatePyEnvScript() {
            var params = new HashMap<String, String>();
            var envVarsPy = generateEnvVarsPy();
            var correctionMultiprocessingWhenAsync = generateCorrectionMultiprocessingWhenAsync();
            var wrappedEnvParams = generateWrappedEnvPy();
            var makeCall = generateMakeCall();
            var importLibsPy = generateImportLibsPy();
            var functionDefinitionsCode = generateFunctionDefinitions();
            params.put("envVarsPy", envVarsPy);
            params.put("correctionMultiprocessingWhenAsync", correctionMultiprocessingWhenAsync);
            params.put("importLibsPy", importLibsPy);
            params.put("functionDefinitionsCode", functionDefinitionsCode.indent(N_INDENT));
            params.put("wrappedEnvParams", wrappedEnvParams.indent(N_INDENT));
            params.put("makeCallBlock", StringSubstitutor.replace("env_${varEnvCode} = ${makeCall}",
                    Map.of("varEnvCode", varEnvCode,
                            "makeCall", makeCall)).indent(N_INDENT));
            if (wrappers.isEmpty()) {
                params.put("importPy", "");
                var template = """
                ${envVarsPy}
                ${correctionMultiprocessingWhenAsync}${importLibsPy}
                if __name__ == "__main__":
                ${functionDefinitionsCode}
                ${wrappedEnvParams}
                ${makeCallBlock}
                """;

                return StringSubstitutor.replace(template, params);
            }

            var importPy = generateImportFromPy();
            params.put("importPy", importPy);

            var template = """
            ${envVarsPy}
            ${correctionMultiprocessingWhenAsync}${importLibsPy}
            ${importPy}
            if __name__ == "__main__":
            ${functionDefinitionsCode}
            ${wrappedEnvParams}
            ${makeCallBlock}
            """;

            return StringSubstitutor.replace(template, params);
        }

        /**
         * <h4>Why {@code AsyncVectorEnv} fails with "Unrecognized option: -c"</h4>
         * <p>
         * {@code AsyncVectorEnv} relies on {@code multiprocessing} to create its workers. With
         * the {@code spawn} and {@code forkserver} start methods, each worker is launched by
         * running {@code [sys.executable, "-c", "from multiprocessing.spawn import
         * spawn_main; ...", "--multiprocessing-fork"]}.
         * <p>
         * When Python is embedded in the JVM through JavaCPP, {@code sys.executable} points to
         * the {@code java} binary rather than a Python interpreter. Each worker therefore
         * becomes {@code java -c ...}, and the JVM rejects the {@code -c} option and exits.
         * One error message is printed per worker.
         *
         * <h4>Why {@code SyncVectorEnv} works</h4>
         * <p>
         * {@code SyncVectorEnv} does not create subprocesses. All environments run in the same
         * process (and the same JVM), so {@code sys.executable} is never used.
         *
         * <h4>Fix for {@code AsyncVectorEnv}</h4>
         * <pre>{@code
         * import multiprocessing
         * multiprocessing.set_executable("/path/of/the/virtualenv/bin/python3")
         * gym.vector.AsyncVectorEnv(env_fns, context="spawn")
         * }</pre>
         *
         * <h4>Which interpreter the worker must run</h4>
         * <p>
         * The worker inherits the path of the parent (the embedded interpreter), including the
         * directory of its extension modules ({@code lib/python3.12/lib-dynload} on Linux,
         * {@code DLLs} on Windows). Those modules are built for the CPython of JavaCPP: a
         * worker that runs <b>another</b> build of Python (the one of the virtualenv, or the
         * one of the system) and loads them dies <b>without any message</b> — the parent only
         * sees a broken pipe.
         * </p>
         * <p>
         * {@link PythonRuntime#workerRuntime()} resolves the interpreter of the worker: the
         * interpreter of the virtualenv configured with
         * {@link PythonRuntime#JAVA_RL_SITE_PACKAGES}, when the worker can keep the path of
         * its own interpreter, or the interpreter of the embedded CPython, which inherits the
         * path of the parent. The cache of JavaCPP extracts that binary without the
         * permission to execute, and the permission is granted there.
         * </p>
         *
         * <h4>Constraints</h4>
         * <ul>
         *   <li>Workers are plain Python processes with <b>no JVM</b>. The {@code env_fns}
         *       must be picklable and importable in the child process, and must not depend on
         *       JavaCPP objects or Java callbacks.</li>
         *   <li>{@code context} is an {@code AsyncVectorEnv}-only parameter.
         *       {@code SyncVectorEnv} does not accept it.</li>
         *   <li>Avoid {@code fork}: forking a process that hosts a JVM with live threads tends
         *       to cause deadlocks.</li>
         *   <li>The interpreter of the worker must <b>exist</b>: it is the one of the
         *       virtualenv of {@link PythonRuntime#JAVA_RL_SITE_PACKAGES}, or, when there is
         *       no virtualenv, the one of the embedded CPython (the value of
         *       {@code sys.exec_prefix} depends on how JavaCPP configured the embedded
         *       Python, and on Linux it points to a prefix that has no {@code bin/python}).</li>
         * </ul>
         *
         * @implNote If the environment depends on the Java side, use {@code SyncVectorEnv}, or
         *           parallelize on the Java side with several {@code Env} instances.
         *
         * @see <a href="https://docs.python.org/3/library/multiprocessing.html#multiprocessing.set_executable">multiprocessing.set_executable (Python docs)</a>
         * @see <a href="https://stackoverflow.com/questions/15636266/embedded-python-multiprocessing-not-working">Stack Overflow: Embedded Python multiprocessing not working</a>
         * @see <a href="https://github.com/pybind/pybind11/pull/5238">pybind11 #5238: multiprocessing spawn test in an embedded interpreter</a>
         * @see <a href="https://pyoxidizer.readthedocs.io/en/stable/pyoxidizer_packaging_multiprocessing.html">PyOxidizer: multiprocessing and {@code sys.executable} sensitivity</a>
         */
        private String generateCorrectionMultiprocessingWhenAsync() {
            if (!async) {
                return "";
            }

            var embeddedInterpreterScript = """
            import multiprocessing, os, sys
            exe = "python.exe" if os.name == "nt" else os.path.join("bin", "python")
            multiprocessing.set_executable(os.path.join(sys.exec_prefix, exe))
            """;

            return PythonRuntime.workerRuntime()
                .map(worker -> {
                    var workerInterpreterScript = """
                    import multiprocessing
                    multiprocessing.set_executable(r"%s")
                    """.formatted(worker.interpreter());

                    if (worker.embeddedPath()) {
                        return workerInterpreterScript;
                    }

                    return workerInterpreterScript + pythonPatchSpawnToKeepVenvWorkerSysPath();
                })
                .orElse(embeddedInterpreterScript);
        }

        /**
         * Python snippet that patches {@code multiprocessing.spawn.get_preparation_data} so the
         * workers of an asynchronous vector environment keep their own {@code sys.path}.
         *
         * <p>By default, {@code spawn} copies the parent's {@code sys.path} into the worker. Here
         * the parent is the embedded CPython, so a worker running the virtualenv interpreter
         * would load the extension modules of another Python build and die without any message.
         * The patch removes {@code "sys_path"} from the preparation data: the parent's path is
         * not changed, and the worker keeps the path of its own virtualenv.
         *
         * <p>Idempotent: the sentinel {@code _no_sys_path} marks the patched function, so running
         * the snippet again, in the same JVM, does not stack another wrapper.
         *
         * <p>Use only when {@link PythonRuntime.WorkerRuntime#ownVenvPath()} is true.
         *
         * @return the Python code of the patch
         */
        private String pythonPatchSpawnToKeepVenvWorkerSysPath() {
            return """
            import multiprocessing.spawn as _spawn
            if not getattr(_spawn.get_preparation_data, "_no_sys_path", False):
                _original = _spawn.get_preparation_data
                def _prep_without_sys_path(name):
                    data = _original(name)
                    data.pop("sys_path", None)
                    return data
                _prep_without_sys_path._no_sys_path = True
                _spawn.get_preparation_data = _prep_without_sys_path
            """;
        }

        @Override
        public Env build() {
            if (async) {
                params.put("context", "'spawn'");
            }

            return new Env(varEnvCode, envName, generatePyEnvScript());
        }
    }
}
