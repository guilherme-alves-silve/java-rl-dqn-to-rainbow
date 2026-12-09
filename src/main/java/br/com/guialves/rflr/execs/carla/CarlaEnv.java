package br.com.guialves.rflr.execs.carla;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import br.com.guialves.rflr.algorithms.buffer.carla.CarlaStatePacker;
import br.com.guialves.rflr.algorithms.buffer.carla.CarlaStateSpec;
import br.com.guialves.rflr.algorithms.buffer.carla.CarlaState;
import br.com.guialves.rflr.algorithms.networks.carla.CarlaMultiBranchBlock;
import br.com.guialves.rflr.gymnasium4j.ActionSpaceType;
import br.com.guialves.rflr.gymnasium4j.EnvResetResult;
import br.com.guialves.rflr.gymnasium4j.EnvStepResult;
import br.com.guialves.rflr.gymnasium4j.IEnv;
import lombok.Cleanup;
import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import org.carla.javacpp.api.*;

import java.awt.image.BufferedImage;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.namedAs;
import static br.com.guialves.rflr.gymnasium4j.ActionSpaceType.*;
import static java.lang.Math.*;

/**
 * A native (Python-free) CARLA environment.
 *
 * <p>The environment talks to the CARLA server through the JavaCPP bindings
 * ({@code io.github.guilherme-alves-silve:carla-simulator-javacpp}) and
 * implements the very same {@link IEnv} contract used by the Python-backed
 * environments of this project, so the whole Rainbow stack (replay buffer,
 * prioritized replay, n-step returns, C51,dueling and noisy networks) is
 * reused as-is.</p>
 *
 * <p>The simulation runs in <b>synchronous mode</b>: the environment applies
 * the control, advances the world with a single tick and then reads the
 * sensors, so every step is deterministic and the observation always belongs
 * to the frame that was just simulated.</p>
 *
 * <p>The observation has three modalities, exactly as in the reference
 * implementation of <i>Modern Computer Vision with PyTorch</i>, chapter 14:</p>
 * <ul>
 *   <li>the <b>camera</b>, as a {@code (3, height, width)} RGB tensor;</li>
 *   <li>the <b>lidar</b>, rasterized into a {@code (1, cells, cells)}
 *       bird's-eye-view depth map;</li>
 *   <li>the <b>proprioception</b>, as a {@code (4)} vector with the speed, the
 *       steering, the throttle and the brake of the last command.</li>
 * </ul>
 *
 * <p>The three modalities are packed into a single vector at the boundary of
 * the pipeline (see {@link CarlaStatePacker}) and split again inside the
 * network (see
 * {@link CarlaMultiBranchBlock}).</p>
 */
@Slf4j
public class CarlaEnv implements IEnv {

    /**
     * The number of frames simulated before the first observation is read, so
     * the sensors have data to deliver.
     */
    public static final int WARMUP_FRAMES = 5;
    public static final long DEFAULT_CLIENT_TIMEOUT = 30L;
    public static final long SENSOR_POLL_TIMEOUT_MS = 1_000L;
    private static final double CONVERT_MS_TO_KM = 3.6;

    /**
     * The distance the car has to move for the spectator to follow it, in meters.
     */
    private static final double SPECTATOR_MIN_MOVE = 0.05;

    /**
     * The angle the car has to turn for the spectator to follow it, in degrees.
     */
    private static final double SPECTATOR_MIN_TURN = 1.0;

    private final CarlaEnvConfig config;
    private final CarlaStateSpec spec;
    private final CarlaFrameConverter frameConverter;
    private final CarlaLidarRasterizer lidarRasterizer;
    private final Random random;

    private Client client;
    private World world;
    private Vehicle egoVehicle;
    private Camera camera;
    private LidarSensor lidar;
    private CollisionSensor collisionSensor;
    private CarlaPopulationManager carlaPopulationMgr;

    /**
     * The spectator of the simulator, the camera of the window of CARLA.
     *
     * <p>The handle is kept, because asking the server for the spectator on
     * every step allocates a new actor for nothing: the only round trip that
     * the spectator costs is the one that moves it.</p>
     */
    private Actor spectator;

    /**
     * The transform of the ego vehicle, read once per step.
     *
     * <p>The reward, the off-road check and the spectator all need the pose of
     * the car, and every read of the transform is a round trip to the server.
     * The transform is therefore read once, right after the tick, and shared
     * by the three.</p>
     */
    private Transform egoTransform;

    /**
     * The last pose given to the spectator, used to keep the camera still
     * while the car does not move.
     */
    private double lastSpectatorX;
    private double lastSpectatorY;
    private double lastSpectatorZ;
    private double lastSpectatorYaw;
    private boolean spectatorPlaced;

    /**
     * The topology of the current map.
     *
     * <p>{@code world.getMap()} is a remote call that downloads the whole
     * road network of the map, and the C++ client does not cache it (only
     * the Python one does). Calling it on every step used to cost more
     * than a quarter of the step, so the topology is fetched once and kept
     * until the environment is closed.</p>
     */
    private MapTopology mapTopology;

    private boolean closed;
    private int steps;
    private long lastTickFrame = -1L;
    /**
     * simulation frame id
     */
    private long lastImageFrame = -1L;
    private VehicleControl lastControl;
    private Location lastLocation;
    private double currentSpeedKmh;

    /**
     * Creates the environment with the default configuration.
     */
    public CarlaEnv() {
        this(CarlaEnvConfig.defaults());
    }

    /**
     * Creates the environment.
     *
     * @param config the configuration of the environment
     */
    public CarlaEnv(CarlaEnvConfig config) {
        this.config = config;
        this.spec = config.stateSpec();
        this.random = new Random();
        this.lastControl = new VehicleControl();
        this.lastLocation = new Location(0, 0, 0);
        this.frameConverter = new CarlaFrameConverter(config.imageHeight(), config.imageWidth());
        this.lidarRasterizer = new CarlaLidarRasterizer();
    }

    @Override
    public String envName() {
        return "CarlaEnv";
    }

    @Override
    public boolean closed() {
        return closed;
    }

    @Override
    public boolean scalarObservation() {
        return false;
    }

    @Override
    public ActionSpaceType actionSpaceType() {
        return DISCRETE;
    }

    @Override
    public String actionSpaceStr() {
        return "Discrete(%d)".formatted(config.actionSpace().actionCount());
    }

    @Override
    public String observationSpaceStr() {
        return "Packed(%s)".formatted(spec);
    }

    @Override
    public ActionResult actionSpaceSample() {
        return ActionResult.nativeResult(
                DISCRETE,
                (long) random.nextInt(config.actionSpace().actionCount())
        );
    }

    @Override
    public EnvResetResult reset(NDManager manager) {
        ensureConnected();
        carlaPopulationMgr.destroyTraffic();
        spawnEgoActors();
        steps = 0;
        lastControl = new VehicleControl();
        currentSpeedKmh = 0;
        for (int i = 0; i < WARMUP_FRAMES; ++i) {
            world.tick();
        }
        // must be run after the world is running
        carlaPopulationMgr.spawnTraffic();
        egoTransform = egoVehicle.getTransform();
        lastLocation = egoTransform.location();

        makeSpectatorFollowEgoVehicle();

        var state = observe(manager);
        return new EnvResetResult(state, getEnvInfo());
    }

    @Override
    public EnvStepResult step(@NonNull ActionResult action,
                              NDManager sub) {
        int idx = action.valueAs(Long.class).intValue();
        var control = config.actionSpace().control(idx);
        lastControl = control;

        egoVehicle.applyControl(control);
        lastTickFrame = world.tick();
        steps++;

        // One round trip for the whole step: the reward, the off-road check
        // and the spectator all read the same pose of the car.
        egoTransform = egoVehicle.getTransform();

        makeSpectatorFollowEgoVehicle();

        var collision = collisionSensor != null && collisionSensor.pollEvent(0) != null;
        var offRoad = offRoad();
        var state = observe(sub);
        var reward = computeReward(collision, offRoad);
        var info = getEnvInfo();
        info.put("collision", collision);

        boolean term = collision || offRoad;
        boolean trunc = steps >= config.maxSteps();
        if (term) {
            info.put("terminal_reason", collision ? "collision" : "off-road");
        }

        return new EnvStepResult(reward, term, trunc, info, state);
    }

    /**
     * Moves the spectator of the simulator so it follows the ego vehicle.
     *
     * <p>The camera is placed behind and above the car, in the frame of the
     * car: the offset is applied along the heading of the vehicle, so the
     * camera stays behind it whatever the direction it drives to, and it
     * looks down at the car.</p>
     *
     * <p>The method is cheap. The handle of the spectator is kept, so the
     * only round trip to the server is the one that moves the camera, and the
     * camera is not moved at all when the car has not moved: a car stopped at
     * a traffic light does not need the camera to follow it.</p>
     */
    private void makeSpectatorFollowEgoVehicle() {
        if (!config.followEgoVehicle() || null == egoTransform) {
            return;
        }

        if (null == spectator) {
            spectator = world.getSpectator();
            if (null == spectator) {
                log.warn("The server has no spectator to follow the ego vehicle");
                return;
            }
        }

        var location = egoTransform.location();
        var rotation = egoTransform.rotation();
        double yaw = toRadians(rotation.yaw());
        double forwardX = cos(yaw);
        double forwardY = sin(yaw);

        double distance = config.spectatorDistance();
        double height = config.spectatorHeight();

        double cameraX = location.x() - forwardX * distance;
        double cameraY = location.y() - forwardY * distance;
        double cameraZ = location.z() + height;

        if (spectatorPlaced && !spectatorMoved(cameraX, cameraY, cameraZ, rotation.yaw())) {
            return;
        }

        try {
            double pitch = -toDegrees(atan2(height, distance));
            spectator.setTransform(new Transform(
                    new Location(cameraX, cameraY, cameraZ),
                    new Rotation(pitch, rotation.yaw(), 0.0)));

            lastSpectatorX = cameraX;
            lastSpectatorY = cameraY;
            lastSpectatorZ = cameraZ;
            lastSpectatorYaw = rotation.yaw();
            spectatorPlaced = true;
        } catch (RuntimeException ex) {
            log.warn("Could not move the spectator: {}", ex.getMessage());
            spectator = null;
        }
    }

    /**
     * Tells whether the camera has to be moved: it does when the car has
     * moved or turned since the last move of the camera.
     *
     * @param cameraX the new position of the camera, in meters
     * @param cameraY the new position of the camera, in meters
     * @param cameraZ the new position of the camera, in meters
     * @param yaw     the new heading of the car, in degrees
     * @return true when the camera has to follow the car
     */
    private boolean spectatorMoved(double cameraX, double cameraY, double cameraZ, double yaw) {
        double moved = sqrt(pow(cameraX - lastSpectatorX, 2)
                + pow(cameraY - lastSpectatorY, 2)
                + pow(cameraZ - lastSpectatorZ, 2));
        return moved > SPECTATOR_MIN_MOVE || abs(yaw - lastSpectatorYaw) > SPECTATOR_MIN_TURN;
    }

    /**
     * Reads the three modalities and packs them into the single vector
     * expected by the pipeline.
     */
    private NDArray observe(NDManager sub) {
        var image = readImage(sub);
        var lidarRaster = readLidar(sub);
        var sensor = readSensor(sub);
        @Cleanup var state = new CarlaState(image, lidarRaster, sensor);
        return CarlaStatePacker.pack(sub, spec, state);
    }

    /**
     * Converts the BGRA frame of the camera into a {@code (3, height, width)}
     * RGB tensor normalized to {@code [0, 1]}.
     */
    private NDArray readImage(NDManager sub) {
        var frame = null == camera? null : camera.pollImage(SENSOR_POLL_TIMEOUT_MS);
        int width = config.imageWidth();
        int height = config.imageHeight();
        lastImageFrame = null == frame? -1L : frame.frame();
        var pixels = null == frame? new byte[width * height * Float.BYTES] : frame.bgra();
        return frameConverter.convert(sub, pixels, height, width);
    }

    /**
     * Rasterize the lidar points into a bird's-eye-view depth map.
     *
     * <p>Every cell of the grid keeps the closest point that falls into it,
     * encoded as {@code 1 - distance / range}, so an empty cell is {@code 0}
     * and a very close obstacle tends to {@code 1}.</p>
     */
    private NDArray readLidar(NDManager sub) {
        int cells = config.lidarCells();
        float range = config.lidarRange();

        var measurement = null == lidar? null : lidar.pollMeasurement(SENSOR_POLL_TIMEOUT_MS);
        if (measurement != null && measurement.points() != null) {
            var cloud = measurement.points();
            var count = measurement.pointCount();
            return lidarRasterizer.rasterize(sub, cloud, count, cells, range);
        }

        return lidarRasterizer.rasterize(sub, new float[0], 0, cells, range);
    }

    /**
     * Reads the proprioception of the vehicle: speed, steering, throttle and
     * brake of the last command.
     *
     * <p>The speed comes from the velocity reported by the simulator.</p>
     */
    private NDArray readSensor(NDManager sub) {
        var velocity = egoVehicle.getVelocity();
        currentSpeedKmh = sqrt(pow(velocity.x(), 2) + pow(velocity.y(), 2)) * CONVERT_MS_TO_KM;
        var data = new float[] {
                (float) (currentSpeedKmh / 100.0),
                lastControl.steer(),
                lastControl.throttle(),
                lastControl.brake()
        };
        var array = sub.create(data, new Shape(data.length));
        array.attach(sub);
        return namedAs(array, "c-sn-to-arr");
    }

    /**
     * The reward of the driving task.
     *
     * <p>The shaping follows the usual CARLA recipe: the agent is rewarded for
     * the distance it covers <b>along its own heading</b> and penalized for
     * driving above the speed limit and for colliding.</p>
     *
     * @param collision whether the vehicle collided during the step
     * @param offRoad whether the vehicle is off-road
     * @return the reward of the step
     */
    private double computeReward(boolean collision,
                                 boolean offRoad) {
        var location = egoTransform.location();
        var rotation = egoTransform.rotation();
        double yaw = toRadians(rotation.yaw());
        double forwardX = Math.cos(yaw);
        double forwardY = Math.sin(yaw);

        double deltaX = location.x() - lastLocation.x();
        double deltaY = location.y() - lastLocation.y();
        double progress = deltaX * forwardX + deltaY * forwardY;

        lastLocation = location;

        double reward = config.progressReward() * progress;
        reward -= config.speedPenalty() * Math.max(0, currentSpeedKmh - config.speedLimit());

        if (collision) {
            reward -= config.collisionPenalty();
        }

        if (offRoad) {
            reward -= config.offRoadPenalty();
        }

        return reward;
    }

    /**
     * Checks whether the vehicle left the road.
     *
     * <p>The waypoint is a native handle, so it is released as soon as the
     * answer is known. The map topology is cached, so this costs a single
     * remote call instead of two.</p>
     */
    private boolean offRoad() {
        @Cleanup var waypoint = mapTopology.getWaypoint(egoTransform.location(), false);
        return null == waypoint || waypoint.getRoadId() < 0;
    }

    /**
     * The distance, in frames, between the last camera frame and the last
     * simulated step.
     *
     * <p>A negative distance means that the camera photographed the world
     * <b>before</b> the control of the step was applied, which is the
     * standard behavior of the CARLA sensors: they capture the world state
     * at the beginning of the frame.</p>
     *
     * @return the frame distance, or {@code -1} when no frame was read yet
     */
    public long imageFrameDelta() {
        if (lastImageFrame < 0 || lastTickFrame < 0) {
            return -1L;
        }

        return lastImageFrame - lastTickFrame;
    }

    @Override
    public BufferedImage render() {
        if (null == camera) return null;
        var image = camera.pollImage(SENSOR_POLL_TIMEOUT_MS);
        return image != null? image.toBufferedImage() : null;
    }

    private Map<Object, Object> getEnvInfo() {
        var envInfo = new HashMap<>();
        envInfo.put("steps", steps);
        envInfo.put("speed-kmh", currentSpeedKmh);
        return envInfo;
    }

    private void ensureConnected() {
        if (world != null) {
            return;
        }

        log.info("Connecting to CARLA at {}:{}", config.host(), config.port());
        this.client = new Client(config.host(), config.port());
        this.client.setTimeout(Duration.ofSeconds(DEFAULT_CLIENT_TIMEOUT));
        this.world = client.getWorld();

        if (config.mapName() != null && !config.mapName().isBlank()) {
            log.info("Loading map {}...", config.mapName());
            world = client.loadWorld(config.mapName());
        }

        var settings = world.getSettings()
                .synchronousMode(true)
                .noRenderingMode(false)
                .fixedDeltaSeconds((double) config.deltaSeconds());
        world.applySettings(settings);
        mapTopology = getMapTopology();
        carlaPopulationMgr = new CarlaPopulationManager(random, config, world, mapTopology);
        log.info("CARLA connected. Map: {}", world.getMapName());
    }

    private void spawnEgoActors() {
        destroyEgoActors();
        var blueprint = findVehicleBlueprint();
        var spawnPoints = world.getSpawnPoints();
        if (spawnPoints.isEmpty()) {
            throw new IllegalArgumentException("The map has no spawn points for the vehicle!");
        }
        this.egoVehicle = spawnVehicle(blueprint, spawnPoints);

        this.camera = world.spawnRgbCamera(egoVehicle,
                new Transform(new Location(1.6, 0.0, 1.7),
                        new Rotation(0, 0, 0)),
                config.imageWidth(),
                config.imageHeight(),
                config.cameraFov());

        this.lidar = world.spawnLidar(egoVehicle,
                new Transform(new Location(0.0, 0.0, 2.5),
                        new Rotation(0.0, 0.0, 0.0)),
                new LidarSensorOptions(32,
                        config.lidarRange(),
                        config.lidarPointsPerSecond(),
                        10.0, 10.0, -30.0));

        this.collisionSensor = world.spawnCollisionSensor(egoVehicle,
                new Transform(new Location(0.0, 0.0, 0.0), new Rotation(0.0, 0.0, 0.0)));

        log.info("Spawned vehicle {} with camera, lidar and collision sensor", egoVehicle.getId());
    }

    /**
     * The topology of the map, fetched on the first use.
     *
     * <p>{@code world.getMap()} is a remote call that downloads the whole road
     * network of the map, and the C++ client does not cache it (only the
     * Python one does). Calling it on every step used to cost more than a
     * quarter of the step, so it is fetched once, when the world is already
     * running, and kept until the environment is closed.</p>
     *
     * @return the topology of the map
     */
    private MapTopology getMapTopology() {
        if (null == mapTopology) {
            mapTopology = world.getMap();
        }

        return mapTopology;
    }

    /**
     * Spawns the vehicle in the first free spawn point of the map.
     *
     * <p>The spawn points are tried in a random order, because a spawn point
     * can be occupied: by the traffic of the map, or by the vehicle of the
     * previous episode, whose destruction is only processed by the server on
     * the next tick (the environment destroys the vehicle and spawns the next
     * one right away, in the same call).</p>
     *
     * @param blueprint   the blueprint of the vehicle
     * @param spawnPoints the spawn points of the map
     * @return the spawned vehicle
     * @throws IllegalStateException when every spawn point of the map is occupied
     */
    private Vehicle spawnVehicle(Blueprint blueprint, List<Transform> spawnPoints) {
        var points = new ArrayList<>(spawnPoints);
        Collections.shuffle(points, random);
        for (var spawnPoint : points) {
            var spawned = world.trySpawnVehicle(blueprint, spawnPoint);
            if (spawned != null) {
                return spawned;
            }

            log.warn("The spawn point {} is occupied, trying the next one", spawnPoint.location());
        }

        throw new IllegalStateException("Could not spawn the vehicle: every spawn point of the map is occupied!");
    }

    private Blueprint findVehicleBlueprint() {
        @Cleanup var blueprints = world.getBlueprintLibrary();
        if (config.vehicleBlueprint() != null && !config.vehicleBlueprint().isBlank()) {
            var blueprint = blueprints.find(config.vehicleBlueprint());
            return blueprint.setAttribute("role_name", "rfrl-vehicle");
        }

        var vehicles = blueprints.filter("vehicle.*");
        if (vehicles.isEmpty()) {
            throw new IllegalStateException("The server has no vehicle blueprint!");
        }

        return vehicles.getFirst().setAttribute("role_name", "rflr-vehicle");
    }

    private void destroyEgoActors() {
        if (camera != null) {
            camera.stop();
            camera.close();
            camera = null;
        }

        if (lidar != null) {
            lidar.stop();
            lidar.close();
            lidar = null;
        }

        if (collisionSensor != null) {
            collisionSensor.stop();
            collisionSensor.close();
            collisionSensor = null;
        }

        if (egoVehicle != null) {
            egoVehicle.close();
            egoVehicle = null;
        }
    }

    public CarlaStateSpec spec() {
        return spec;
    }

    public CarlaEnvConfig config() {
        return config;
    }

    /**
     * The number of steps taken in the current episode.
     *
     * @return the step counter
     */
    public int steps() {
        return steps;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        if (carlaPopulationMgr != null) {
            carlaPopulationMgr.destroyTraffic();
            carlaPopulationMgr = null;
        }

        destroyEgoActors();
        if (mapTopology != null) {
            mapTopology.close();
            mapTopology = null;
        }

        if (world != null) {
            try {
                var settings = world.getSettings().synchronousMode(false);
                world.applySettings(settings);
            } catch (RuntimeException ex) {
                log.warn("Could not restore the simulation settings", ex);
            }
            world.close();
            world = null;
        }

        if (client != null) {
            client.close();
            client = null;
        }
    }

    @Override
    public boolean vectorized() {
        return false;
    }
}
