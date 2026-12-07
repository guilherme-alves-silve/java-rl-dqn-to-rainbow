package br.com.guialves.rflr.execs.carla;

import lombok.Cleanup;
import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import org.carla.javacpp.api.*;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

@Slf4j
public class CarlaPopulationManager {

    /**
     * The lateral distance from the edge of the road to the sidewalk, in
     * meters, where the pedestrians are spawned.
     */
    private static final double SIDEWALK_OFFSET_M = 1.5;

    /** The walking speed of the pedestrians, in m/s. */
    private static final float WALKER_SPEED_MS = 1.4f;

    /** The id of the blueprint of the AI controller of the pedestrians. */
    private static final String WALKER_CONTROLLER_BLUEPRINT = "controller.ai.walker";

    private final CarlaEnvConfig config;
    private final World world;
    private final Random random;
    private final List<Vehicle> vehicles;
    private final List<Walker> walkers;
    private final List<WalkerController> walkerControllers;
    private final MapTopology mapTopology;

    public CarlaPopulationManager(@NonNull Random random,
                                  @NonNull CarlaEnvConfig config,
                                  @NonNull World world,
                                  @NonNull MapTopology mapTopology) {
        this.config = config;
        this.world = world;
        this.random = random;
        this.mapTopology = mapTopology;
        this.vehicles = new ArrayList<>();
        this.walkers = new ArrayList<>();
        this.walkerControllers = new ArrayList<>();
    }

    /**
     * Spawns the population of the map: the pedestrians and the traffic
     * vehicles.
     *
     * <p>They are spawned when the world is already running, and not with the
     * vehicle of the episode: the traffic drives itself and the pedestrians
     * walk on their own, so they are the dynamics of the scenery, and they
     * need a running world to be placed.</p>
     *
     * <p>The pedestrians come <b>first</b>, and the traffic after them: the
     * route of a pedestrian is computed by the navigation mesh of the client,
     * and computing it while the traffic vehicles are being added to the
     * crowd crashes the client with a stack overflow (the traffic is added
     * to the crowd of the navigation mesh as an obstacle, and the search of
     * the route of the pedestrian is done on that inconsistent crowd).</p>
     *
     * <p>The population of the previous episode is destroyed before the new
     * one is spawned so the map always has the same number of actors,
     * and they never pile up on the server.</p>
     */
    public void spawnTraffic() {
        spawnWalkers();
        spawnVehicles();
    }

    /**
     * Spawns the pedestrians of the map, each one driven by an AI controller
     * that walks it towards a random point of the navigation mesh.
     *
     * <p>Why we use world.tick()? The AI controller of a pedestrian needs the pedestrian to be on the
     * navigation mesh, at a valid position: the path to its target is
     * computed from that position. The transform of a pedestrian is only
     * propagated to the client on the next tick, so the controller would
     * start it at (0, 0, 0), outside the navigation mesh, and the
     * search of the path would fail.</p>
     *
     * <p>About the path: The targets are given to the controllers only when all of them are
     * started: the search of the path of a pedestrian is the most
     * expensive operation of the reset, and doing it one by one, right
     * after the controller of that pedestrian is started, leaves the
     * navigation mesh of the client in a state that makes the next search
     * crash it.</p>
     */
    private void spawnWalkers() {
        int count = config.actorsWalkers();
        if (count <= 0) return;

        @Cleanup var blueprints = world.getBlueprintLibrary();
        var walkerBlueprints = blueprints.filter("walker.pedestrain.*");
        if (walkerBlueprints.isEmpty()) {
            walkerBlueprints = blueprints.filter("walker.*");
        }

        if (walkerBlueprints.isEmpty()) {
            log.warn("The server has no walker blueprint!");
            return;
        }

        var controllerBlueprint = blueprints.find(WALKER_CONTROLLER_BLUEPRINT);
        var spawnPoints = getShuffledSpawnPoints();
        if (spawnPoints.isEmpty()) {
            log.warn("The map has no spawn points for walkers!");
            return;
        }

        var transforms = new ArrayList<Transform>();
        var spawned = new ArrayList<Walker>();
        for (var spawnPoint : spawnPoints) {
            if (spawned.size() >= count) break;
            var transform = sidewalkTransform(spawnPoint.location(), mapTopology);
            if (null == transform) continue;

            var blueprint = walkerBlueprints.get(random.nextInt(walkerBlueprints.size()));
            blueprint.setAttribute("is_invincible", "true");
            var walker = world.trySpawnWalker(blueprint, transform);
            if (null == walker) continue;

            spawned.add(walker);
            transforms.add(transform);
        }

        // The effect starts after this
        world.tick();

        var controllers = new ArrayList<WalkerController>();
        var alive = new ArrayList<Walker>();
        for (int i = 0; i < spawned.size(); ++i) {
            var walker = spawned.get(i);
            var transform = transforms.get(i);
            var controller = world.trySpawnWalkerController(controllerBlueprint, transform, walker);
            if (null == controller) {
                destroyActor(walker);
                continue;
            }

            controller.start();
            controller.setMaxSpeed(WALKER_SPEED_MS);
            alive.add(walker);
            controllers.add(controller);
        }

        for (var controller : controllers) {
            var target = world.getRandomLocationFromNavigation();
            var destination = target.orElse(new Location(0, 0, 0));
            controller.goToLocation(destination);
        }

        walkers.addAll(alive);
        walkerControllers.addAll(controllers);
        log.info("Spawned {} pedestrians", walkers.size());
    }

    /**
     * A point of the sidewalk next to a point of the road, with the
     * orientation of the road.
     *
     * <p>The waypoint of the location gives the center of the road and the
     * width of the lane, so the point is the width of the lane plus the
     * sidewalk offset away from the center, on the right of the road.</p>
     *
     * @param roadLocation a point of the road
     * @return the point of the sidewalk, or null when the map has no waypoint
     *         there
     */
    private Transform sidewalkTransform(Location roadLocation, MapTopology mapTopology) {
        @Cleanup var waypoint = mapTopology.getWaypoint(roadLocation, true);
        if (null == waypoint) return null;

        var road = waypoint.getTransform();
        var center = road.location();
        double roadRotationYaw = road.rotation().yaw();
        double yaw = Math.toRadians(roadRotationYaw);
        double offset = waypoint.getLaneWidth() / 2.0 + SIDEWALK_OFFSET_M;
        var location = new Location(center.x() + Math.sin(yaw) * offset,
                center.y() - Math.cos(yaw) * offset,
                center.z() + 0.5
        );

        return new Transform(location, new Rotation(0.0, roadRotationYaw, 0.0));
    }

    /**
     * Spawns the traffic vehicles of the map, driven by the autopilot of the
     * server.
     *
     * <p>The traffic is spawned with the episode and destroyed with it, so the
     * map is always in the same state at the beginning of an episode, and the
     * actors do not pile up on the server during a long training.</p>
     */
    private void spawnVehicles() {
        int count = config.actorsVehicles();
        if (count <= 0) return;

        @Cleanup var blueprints = world.getBlueprintLibrary();
        var vehicleBlueprints = blueprints.filter("vehicle.*");
        if (vehicleBlueprints.isEmpty()) {
            log.warn("The server has no vehicle blueprint for the vehicles!");
            return;
        }

        var spawnPoints = getShuffledSpawnPoints();
        if (spawnPoints.isEmpty()) {
            log.warn("The map has no spawn points for vehicles!");
            return;
        }

        for (var spawnPoint : spawnPoints) {
            if (vehicles.size() >= count) break;
            var blueprint = vehicleBlueprints.get(random.nextInt(vehicleBlueprints.size()));
            var vehicle = world.trySpawnVehicle(blueprint, spawnPoint);
            if (null == vehicle) continue;
            vehicle.setAutopilot(true);
            vehicles.add(vehicle);
        }

        log.info("Spawned {} vehicles", vehicles.size());
    }

    private List<Transform> getShuffledSpawnPoints() {
        var spawnPoints = world.getSpawnPoints();
        if (spawnPoints.isEmpty()) {
            return Collections.emptyList();
        }

        var points = new ArrayList<>(spawnPoints);
        Collections.shuffle(points, random);
        return spawnPoints;
    }

    /**
     * Destroys the traffic vehicles and the pedestrians of the map.
     *
     * <p>The actors are destroyed on the server <b>and</b> their native handle
     * is released: closing the handle alone would leave the actors alive on
     * the server, and they would pile up during a long training.</p>
     *
     * <p>The traffic manager of the server keeps a reference to the vehicles it
     * drives, so the autopilot has to be released <b>before</b> the vehicle is
     * destroyed: otherwise the server refuses the destruction (and the client
     * crashes when the manager still holds the actor). The same applies to the
     * AI of the pedestrians, which has to be stopped before the controller is
     * destroyed.</p>
     */
    public void destroyTraffic() {
        for (var controller : walkerControllers) {
            try {
                controller.stop();
            } catch (Exception e) {
                log.warn("Could not stop the AI of a pedestrian: {}", e.getMessage());
            }
            destroyActor(controller);
        }
        walkerControllers.clear();

        for (var walker : walkers) {
            destroyActor(walker);
        }
        walkers.clear();

        for (var traffic : vehicles) {
            try {
                traffic.setAutopilot(false);
            } catch (Exception e) {
                log.warn("Could not release the autopilot of a traffic vehicle: {}", e.getMessage());
            }
            destroyActor(traffic);
        }
        vehicles.clear();
    }

    /**
     * Destroys an actor on the server and releases its native handle.
     *
     * <p>A failure to destroy is not fatal: the actor may have been destroyed
     * already by the traffic manager of the server, and the handle still has
     * to be released.</p>
     *
     * @param actor the actor to destroy
     */
    private void destroyActor(Actor actor) {
        try (actor) {
            if (!actor.isDestroyed()) {
                actor.destroy();
            }
        } catch (Exception e) {
            log.warn("Could not destroy an actor of the map: {}", e.getMessage());
        }
    }
}
