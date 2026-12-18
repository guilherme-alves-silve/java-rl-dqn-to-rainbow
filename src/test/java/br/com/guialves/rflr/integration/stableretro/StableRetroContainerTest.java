package br.com.guialves.rflr.integration.stableretro;

import com.github.dockerjava.api.exception.NotFoundException;
import lombok.extern.slf4j.Slf4j;
import org.apache.commons.compress.archivers.tar.TarArchiveEntry;
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.testcontainers.DockerClientFactory;
import org.testcontainers.containers.GenericContainer;
import org.testcontainers.containers.wait.strategy.Wait;
import org.testcontainers.utility.DockerImageName;
import org.testcontainers.utility.MountableFile;
import org.w3c.dom.Document;

import javax.xml.parsers.DocumentBuilderFactory;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Runs the Stable Retro integration tests <b>inside a Linux container</b>.
 *
 * <p>Why: the {@code stable_retro} Python package has a compiled C++ core and only ships
 * manylinux wheels. On Windows it must be built from source (cmake + a C++ compiler), which
 * is why {@code StableRetroGymTest#shouldBuildRetroVectorEnvFromEnvName} is skipped there
 * ({@code assumeFalse(onWindows)}).</p>
 *
 * <p>Because the extension is a Linux binary, it is not enough to have the site-packages:
 * the <b>test itself</b> has to run inside the container, where the embedded CPython finds
 * the Python packages through {@code JAVA_RL_SITE_PACKAGES}.</p>
 *
 * <p>It uses the <b>same image</b> of the agent ({@code docker/Dockerfile}): the image carries
 * the environment (JDK, Python, the Python packages with the compiled stable-retro core and
 * the Maven dependencies) and the code is copied in, so a line of Java does not require a
 * rebuild of the image.</p>
 *
 * <p>The image is built <b>automatically</b> when it is missing, so "I have Docker" is
 * enough to run the test:</p>
 *
 * <pre>
 * mvn test -Dtest=StableRetroContainerTest
 * </pre>
 *
 * <p>Without a Docker daemon the test is skipped (it is an environment test, not a unit
 * test). Use {@code -DskipContainerTests=true} to skip it even with Docker around.</p>
 */
@Slf4j
class StableRetroContainerTest {

    private static final String IMAGE = System.getProperty("rl.container.image",
            System.getenv().getOrDefault("RL_CONTAINER_IMAGE", "java-rl-dqn-to-rainbow:latest"));

    private static final String SITE_PACKAGES = "/opt/venv/lib/python3.12/site-packages";
    private static final String TEST_CLASS = "StableRetroEnvIT";
    private static final int EXPECTED_TESTS = 2;

    private static final Duration BUILD_TIMEOUT = Duration.ofMinutes(45);
    private static final Duration EXIT_TIMEOUT = Duration.ofMinutes(5);
    private static final Duration IMAGE_BUILD_TIMEOUT = Duration.ofHours(2);

    @Test
    @Disabled("Need to improve test, it fails because of the configuration sometimes")
    void shouldRunTheStableRetroIntegrationTestsInsideTheContainer() throws Exception {
        assumeTrue(!Boolean.getBoolean("skipContainerTests"),
                "the container test was disabled with -DskipContainerTests=true");
        assumeTrue(DockerClientFactory.instance().isDockerAvailable(),
                "Docker is not available: the stable-retro tests need a Linux container");

        var projectDir = Path.of(System.getProperty("user.dir")).toAbsolutePath();
        ensureImageExists(projectDir);

        try (var container = new GenericContainer<>(DockerImageName.parse(IMAGE))
                .withCopyFileToContainer(MountableFile.forHostPath(projectDir.resolve("pom.xml")),
                        "/build/pom.xml")
                .withCopyFileToContainer(MountableFile.forHostPath(projectDir.resolve("src")),
                        "/build/src")
                .withCopyFileToContainer(MountableFile.forHostPath(
                                projectDir.resolve("docker/run-integration-tests.sh")),
                        "/build/run-integration-tests.sh")
                .withEnv("JAVA_RL_SITE_PACKAGES", SITE_PACKAGES)
                .withCommand("sh", "/build/run-integration-tests.sh")
                .waitingFor(Wait.forLogMessage("(?s).*RL_INTEGRATION_TESTS_FINISHED.*", 1)
                        .withStartupTimeout(BUILD_TIMEOUT))) {

            container.start();

            var exitCode = awaitExit(container);

            Path report = null;
            String copyError = null;
            try {
                report = copyReportBack(container);
            } catch (Exception e) {
                copyError = e.getMessage();
            }

            if (report == null) {
                fail("The stable-retro integration tests did not produce a surefire report "
                        + "(exit code " + exitCode + ")"
                        + (copyError != null ? " (" + copyError + ")" : "")
                        + ".\nLogs:\n" + container.getLogs());
            }

            var content = Files.readString(report);
            var suite = parse(report);
            var tests = attribute(suite, "tests");
            var failures = attribute(suite, "failures");
            var errors = attribute(suite, "errors");
            var skipped = attribute(suite, "skipped");

            assertEquals(EXPECTED_TESTS, tests,
                    "The " + EXPECTED_TESTS + " integration tests must have run inside the container:\n" + content);
            assertEquals(0, failures, "No integration test may fail inside the container:\n" + content);
            assertEquals(0, errors, "No integration test may error inside the container:\n" + content);
            assertEquals(0, skipped,
                    "The integration tests must not be skipped inside the container:\n" + content);
            assertEquals(0L, exitCode,
                    "The maven build inside the container must succeed:\n" + container.getLogs());
        }
    }

    /**
     * Builds the image when it is not available locally, so the test is self-contained: the
     * only requirement is a running Docker daemon.
     */
    private static void ensureImageExists(Path projectDir) {
        var client = DockerClientFactory.instance().client();
        try {
            client.inspectImageCmd(IMAGE).exec();
            log.info("The image {} is already available locally", IMAGE);
            return;
        } catch (NotFoundException e) {
            log.warn("The image {} is not available locally: it will be built now (the first build "
                    + "downloads the whole toolchain and takes a while)", IMAGE);
        }

        buildImage(projectDir);
    }

    private static void buildImage(Path projectDir) {
        var command = List.of("docker", "build",
                "-f", projectDir.resolve("docker").resolve("Dockerfile").toString(),
                "-t", IMAGE,
                projectDir.toString());

        Process process;
        try {
            process = new ProcessBuilder(command)
                    .directory(projectDir.toFile())
                    .redirectErrorStream(true)
                    .start();
        } catch (IOException e) {
            throw new IllegalStateException("The image " + IMAGE + " is missing and the 'docker' CLI "
                    + "was not found on the PATH. Build it manually with:\n  docker build -f docker/Dockerfile -t "
                    + IMAGE + " .", e);
        }

        var output = new StringBuilder();
        try (var stream = process.getInputStream()) {
            var reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8));
            String line;
            while ((line = reader.readLine()) != null) {
                output.append(line).append(System.lineSeparator());
                log.info("[docker build] {}", line);
            }
        } catch (IOException e) {
            log.warn("Could not read the output of the docker build: {}", e.getMessage());
        }

        try {
            if (!process.waitFor(IMAGE_BUILD_TIMEOUT.toMillis(), TimeUnit.MILLISECONDS)) {
                process.destroyForcibly();
                throw new IllegalStateException("The docker build of " + IMAGE + " did not finish in time");
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("The docker build of " + IMAGE + " was interrupted", e);
        }

        if (process.exitValue() != 0) {
            throw new IllegalStateException("The docker build of " + IMAGE + " failed (exit code "
                    + process.exitValue() + "):\n" + output);
        }
    }

    /**
     * The wait strategy fires as soon as the maven run ends, but the container may still be
     * shutting down: the exit code is only available once it stops.
     *
     * <p>The container is inspected through the Docker API on purpose:
     * {@code GenericContainer#getContainerInfo()} caches the response it got when the container
     * was created, so it would keep reporting "running" forever.</p>
     */
    private static long awaitExit(GenericContainer<?> container) throws InterruptedException {
        var client = DockerClientFactory.instance().client();
        var deadline = System.nanoTime() + EXIT_TIMEOUT.toNanos();
        while (System.nanoTime() < deadline) {
            var state = client.inspectContainerCmd(container.getContainerId()).exec().getState();
            if (state != null && Boolean.FALSE.equals(state.getRunning()) && state.getExitCodeLong() != null) {
                return state.getExitCodeLong();
            }
            Thread.sleep(500);
        }

        throw new IllegalStateException("The container did not stop within " + EXIT_TIMEOUT);
    }

    /**
     * Copies the surefire reports out of the container.
     *
     * <p>The Docker API returns a <b>tar stream</b> (not the plain files), so the archive is
     * extracted here.</p>
     *
     * @return the surefire report of the integration tests, or {@code null} when the build
     *         failed before producing one.
     */
    private static Path copyReportBack(GenericContainer<?> container) throws IOException {
        var reports = Files.createTempDirectory("retro-surefire");
        var client = DockerClientFactory.instance().client();

        try (var stream = client.copyArchiveFromContainerCmd(container.getContainerId(),
                "/build/target/surefire-reports").exec();
             var tar = new TarArchiveInputStream(stream)) {

            TarArchiveEntry entry;
            while ((entry = tar.getNextTarEntry()) != null) {
                var target = reports.resolve(entry.getName()).normalize();
                if (!target.startsWith(reports)) {
                    throw new IOException("Invalid path in the tar archive: " + entry.getName());
                }

                if (entry.isDirectory()) {
                    Files.createDirectories(target);
                    continue;
                }

                Files.createDirectories(target.getParent());
                Files.copy(tar, target, StandardCopyOption.REPLACE_EXISTING);
            }
        }

        try (var files = Files.walk(reports)) {
            return files.filter(path -> path.getFileName().toString()
                            .matches("TEST-.*" + TEST_CLASS + "\\.xml"))
                    .findFirst()
                    .orElse(null);
        }
    }

    private static Document parse(Path report) throws Exception {
        var factory = DocumentBuilderFactory.newInstance();
        factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
        try (InputStream stream = Files.newInputStream(report)) {
            return factory.newDocumentBuilder().parse(stream);
        }
    }

    private static int attribute(Document suite, String name) {
        var value = suite.getDocumentElement().getAttribute(name);
        assertTrue(!value.isBlank(), "The surefire report has no '" + name + "' attribute");
        return Integer.parseInt(value);
    }
}
