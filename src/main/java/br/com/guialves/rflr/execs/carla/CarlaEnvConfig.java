package br.com.guialves.rflr.execs.carla;

import br.com.guialves.rflr.algorithms.buffer.carla.CarlaStateSpec;
import br.com.guialves.rflr.execs.carla.space.CarlaActionSpace;

/**
 * Configuration of the CARLA environment.
 *
 * <p>Every value can be overridden through the system properties used by the
 * rest of the project (for instance {@code -Dcarla.host=localhost}), so a
 * run can be reconfigured without recompiling.</p>
 *
 * @param host             the host of the CARLA server
 * @param port             the RPC port of the CARLA server
 * @param mapName          the map to load, {@code null} to keep the current one
 * @param vehicleBlueprint the blueprint of the vehicle, {@code null} for the first available
 * @param imageWidth       the width of the camera, in pixels
 * @param imageHeight      the height of the camera, in pixels
 * @param cameraFov        the horizontal field of view of the camera, in degrees
 * @param lidarCells       the side of the bird's-eye-view grid of the lidar raster
 * @param lidarRange       the range covered by the lidar raster, in meters
 * @param lidarPointsPerSecond the point rate of the lidar sensor
 * @param maxSteps         the maximum number of steps of an episode
 * @param deltaSeconds     the fixed time step of the simulation, in seconds
 * @param speedLimit       the speed above which the penalty applies, in km/h
 * @param speedPenalty     the penalty per km/h above the speed limit
 * @param collisionPenalty the penalty of a collision
 * @param offRoadPenalty   the penalty being off-road
 * @param progressReward   the reward per meter of progress along the heading
 * @param followEgoVehicle the spectator of GUI will follow the ego vehicle
 * @param spectatorDistance how far behind the car the spectator stays, in meters
 * @param spectatorHeight   how high above the car the spectator stays, in meters
 * @param actionSpace       the discrete action set of the environment
 */
public record CarlaEnvConfig(String host,
                             int port,
                             String mapName,
                             String vehicleBlueprint,
                             int imageWidth,
                             int imageHeight,
                             float cameraFov,
                             int lidarCells,
                             float lidarRange,
                             int lidarPointsPerSecond,
                             int maxSteps,
                             float deltaSeconds,
                             float speedLimit,
                             float speedPenalty,
                             float collisionPenalty,
                             float offRoadPenalty,
                             float progressReward,
                             int actorsVehicles,
                             int actorsWalkers,
                             boolean followEgoVehicle,
                             float spectatorDistance,
                             float spectatorHeight,
                             CarlaActionSpace actionSpace) {

    public CarlaEnvConfig {
        if (host == null || host.isBlank()) {
            throw new IllegalArgumentException("The CARLA host cannot be empty!");
        }
        if (port <= 0) {
            throw new IllegalArgumentException("The CARLA port must be positive!");
        }
        if (imageWidth <= 0 || imageHeight <= 0) {
            throw new IllegalArgumentException("The camera resolution must be positive!");
        }
        if (lidarCells <= 0) {
            throw new IllegalArgumentException("The lidar grid must be positive!");
        }
        if (maxSteps <= 0) {
            throw new IllegalArgumentException("The episode limit must be positive!");
        }
        if (spectatorDistance <= 0) {
            throw new IllegalArgumentException("The distance of the spectator must be positive!");
        }
        if (spectatorHeight <= 0) {
            throw new IllegalArgumentException("The height of the spectator must be positive!");
        }
        if (actionSpace == null) {
            throw new IllegalArgumentException("The action space of the environment cannot be null!");
        }
    }

    /**
     * The layout of the packed observation produced by this environment.
     *
     * <p>The camera contributes three channels (RGB), the lidar one channel
     * (the bird's-eye-view depth raster) and the proprioception four values
     * (speed, steering, throttle and brake).</p>
     *
     * @return the observation layout
     */
    public CarlaStateSpec stateSpec() {
        return new CarlaStateSpec(3, imageHeight, imageWidth, 1, lidarCells, lidarCells, 4);
    }

    /**
     * The default configuration: a local server on the default port, a
     * 128x128 camera and a 64x64 lidar raster, with the OpenCV implementation
     * of the observation.
     *
     * @return the default configuration
     */
    public static CarlaEnvConfig defaults() {
        return new CarlaEnvConfig(
                "localhost",
                2000,
                "Town01_Opt",
                "vehicle.tesla.model3",
                128,
                128,
                110f,
                64,
                20f,
                20_000,
                400,
                0.05f,
                80f,
                0.05f,
                50f,
                50f,
                1f,
                10,
                10,
                true,
                8f,
                3.5f,
                CarlaActionSpace.BASIC);
    }
}
