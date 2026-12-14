package br.com.guialves.rflr.integration.stableretro;

import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import br.com.guialves.rflr.gymnasium4j.StableRetroGym;
import br.com.guialves.rflr.gymnasium4j.VecEnvStepResults;
import br.com.guialves.rflr.python.PythonRuntime;
import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Integration tests that drive a <b>real</b> Stable Retro environment through the embedded
 * CPython (JavaCPP).
 *
 * <p>They are tagged with {@code integration}, which means they are <b>excluded</b> from the
 * default {@code mvn test} run and only executed by the {@code run-integration} profile
 * ({@code mvn -Prun-integration test}) or explicitly, from inside the container that carries
 * the compiled {@code stable_retro} core.</p>
 *
 * <p><b>Why a container is needed.</b> The {@code stable_retro} Python package ships a
 * compiled C++ core; the manylinux wheels are not loadable by the Windows CPython that the
 * JVM embeds. The Docker image built from {@code docker/Dockerfile} carries the compiled core,
 * so the test only runs where the package can actually be imported.</p>
 *
 * <p><b>Which game is used.</b> {@code Airstriker-Genesis-v0} is the only Stable Retro game
 * whose ROM is redistributed inside the {@code stable_retro} wheel itself (as
 * {@code data/stable/Airstriker-Genesis-v0/rom.md}). Every other game needs a ROM file that
 * the user owns, which would make the test impossible to run on a fresh machine — and
 * impossible to run on CI.</p>
 *
 * <p><b>Why a single environment.</b> Stable Retro allows only one emulator per process
 * ("Cannot create multiple emulator instances per process"), so a vector environment with
 * more than one Stable Retro instance cannot be built inside the JVM. The second test covers
 * the lifecycle that this constraint imposes: the emulator is released when the environment
 * is closed, and a new one can be created afterwards.</p>
 *
 * <p>When the {@code stable_retro} package cannot be imported (Windows host without WSL2, no
 * {@code JAVA_RL_SITE_PACKAGES} pointing to a virtualenv with the package, …) the tests are
 * <b>skipped</b> instead of failed: they are environment tests, not unit tests.</p>
 */
@Tag("integration")
@Slf4j
class StableRetroEnvIT {

    /**
     * The only game whose ROM ships with the {@code stable_retro} wheel.
     */
    private static final String GAME = "Airstriker-Genesis-v0";

    /**
     * Genesis frames are RGB.
     */
    private static final int CHANNELS = 3;

    @BeforeAll
    static void requireStableRetro() {
        assumeTrue(isStableRetroAvailable(),
                "the stable_retro package is not available: it only installs on Linux/macOS "
                        + "(inside the Docker image) and needs JAVA_RL_SITE_PACKAGES to point to "
                        + "the virtualenv that carries it");
    }

    @Test
    @DisplayName("A Stable Retro env must be created, reset and stepped from Java")
    void shouldRunTheStableRetroEnvironment() {
        try (var manager = NDManager.newBaseManager();
             var env = StableRetroGym.builder()
                     .envName(GAME)
                     .numberOfEnvs(1)
                     .build()) {

            log.info("action space: {}, single action space: {}, observation space: {}",
                    env.actionSpaceStr(), env.singleActionSpaceStr(), env.observationSpaceStr());

            assertTrue(env.vectorized(), "StableRetroGym always builds a vector environment");
            assertTrue(env.observationSpaceStr().contains("uint8"),
                    "the Genesis frame must be a uint8 image: " + env.observationSpaceStr());

            try (var reset = env.reset(manager)) {
                assertNotNull(reset.state());
                assertEquals(DataType.UINT8, reset.state().getDataType());
                assertEquals(4, reset.state().getShape().dimension(),
                        "the observation must be (batch, height, width, channels): " + reset.state().getShape());
                assertEquals(1, reset.state().getShape().get(0), "the batch must have a single environment");
                assertEquals(CHANNELS, reset.state().getShape().get(3), "the frame must have 3 channels");
                assertTrue(reset.state().getShape().get(1) > 0, "the frame must have a height");
                assertTrue(reset.state().getShape().get(2) > 0, "the frame must have a width");
            }

            try (var action = env.actionSpaceSample()) {
                var step = env.stepVec(action, manager);
                try {
                    assertNotNull(step.states());
                    assertNotNull(step.info());
                    assertFalse(step.anyTerm(), "a random policy must not die on the first frame");
                    assertEquals(CHANNELS, step.states().getShape().get(3),
                            "the stepped frame must have 3 channels");
                } finally {
                    close(step);
                }
            }
        }
    }

    @Test
    @DisplayName("The Stable Retro emulator must be released when the environment is closed")
    void shouldReleaseTheEmulatorWhenTheEnvironmentIsClosed() {
        // Stable Retro refuses to create a second emulator while the first one is alive, so the
        // environment must release it when it is closed.
        try (var first = StableRetroGym.builder().envName(GAME).numberOfEnvs(1).build();
             var manager = NDManager.newBaseManager()) {
            first.reset(manager).close();
        }

        try (var manager = NDManager.newBaseManager();
             var second = StableRetroGym.builder()
                     .envName(GAME)
                     .numberOfEnvs(1)
                     .build()) {

            try (var reset = second.reset(manager)) {
                assertNotNull(reset.state());
                assertEquals(1, reset.state().getShape().get(0));
            }

            try (var action = second.actionSpaceSample()) {
                var step = second.stepVec(action, manager);
                try {
                    assertNotNull(step.states());
                } finally {
                    close(step);
                }
            }
        }
    }

    /**
     * Releases the batched observation and the per-environment views built on top of it.
     */
    private static void close(VecEnvStepResults step) {
        step.close();
        var states = step.states();
        if (states != null && !states.isReleased()) {
            states.close();
        }
    }

    /**
     * Probes the embedded CPython: the package can only be imported where the compiled core is
     * installed, which is the whole point of this test.
     */
    private static boolean isStableRetroAvailable() {
        try {
            PythonRuntime.initPython();
            PythonRuntime.exec("import stable_retro");
            return true;
        } catch (Exception | LinkageError e) {
            log.info("stable_retro is not available: {}", e.getMessage());
            return false;
        }
    }
}
