package br.com.guialves.rflr.execs.carla;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Socket;

/**
 * Probe of the CARLA server used by the tests that need the simulator.
 *
 * <p>The tests that talk to the simulator check the server before they run and
 * skip themselves when it is not there, so the suite stays green on a machine
 * without CARLA.</p>
 *
 * <p>To start the simulator:</p>
 * <pre>{@code
 * /path/to/CarlaUE4 -carla-rpc-port=2000 -quality-level=Low -resx=1280 -resy=720
 * }</pre>
 */
public final class CarlaServer {

    /** The timeout of the connection to the server, in milliseconds. */
    private static final int TIMEOUT_MS = 1500;

    private CarlaServer() {
        throw new IllegalStateException("No CarlaServer!");
    }

    /**
     * The host of the CARLA server.
     *
     * @return the value of the property {@code carla.host}, or {@code localhost}
     */
    public static String host() {
        return System.getProperty("carla.host", "localhost");
    }

    /**
     * The port of the CARLA server.
     *
     * @return the value of the property {@code carla.port}, or 2000
     */
    public static int port() {
        return Integer.parseInt(System.getProperty("carla.port", "2000"));
    }

    /**
     * Checks whether a CARLA server is listening on {@link #host()}:{@link #port()}.
     *
     * <p>The check is a plain TCP connection: it does not speak the CARLA
     * protocol, it only tells whether the port is open, which is enough to
     * decide whether the tests that need the simulator can run.</p>
     *
     * @return true when the server answers
     */
    public static boolean isUp() {
        try (var socket = new Socket()) {
            socket.connect(new InetSocketAddress(host(), port()), TIMEOUT_MS);
            return true;
        } catch (IOException e) {
            return false;
        }
    }
}
