package br.com.guialves.rflr.execs.carla.space;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class CarlaFinerActionConverterTest {

    private static final float DELTA = 1e-6f;

    @Test
    void shouldHaveSevenSteerLevels() {
        assertEquals(7, CarlaFinerActionConverter.STEER_LEVELS);
    }

    @Test
    void shouldHaveSevenAccelerationLevels() {
        assertEquals(7, CarlaFinerActionConverter.ACCELERATION_LEVELS);
    }

    @Test
    void shouldHaveFortyNineActions() {
        assertEquals(49, CarlaFinerActionConverter.ACTION_COUNT);
        assertEquals(
                CarlaFinerActionConverter.STEER_LEVELS * CarlaFinerActionConverter.ACCELERATION_LEVELS,
                CarlaFinerActionConverter.ACTION_COUNT
        );
    }

    @Test
    void shouldDecodeFirstActionAsFirstSteerAndFirstAccel() {
        // action 0 = (steerIndex 0, accelIndex 0) = (-1, -1)
        assertEquals(-1f, CarlaFinerActionConverter.control(0).steer(), DELTA);
        assertEquals(0f, CarlaFinerActionConverter.control(0).throttle(), DELTA);
        assertEquals(1f, CarlaFinerActionConverter.control(0).brake(), DELTA);
    }

    @Test
    void shouldDecodeLastActionAsLastSteerAndLastAccel() {
        // action 48 = (steerIndex 6, accelIndex 6) = (1, 1)
        int last = CarlaFinerActionConverter.ACTION_COUNT - 1;
        assertEquals(1f, CarlaFinerActionConverter.control(last).steer(), DELTA);
        assertEquals(1f, CarlaFinerActionConverter.control(last).throttle(), DELTA);
        assertEquals(0f, CarlaFinerActionConverter.control(last).brake(), DELTA);
    }

    @Test
    void shouldDecodeActionBySteerAsSlowDimensionAndAccelAsFastDimension() {
        // action = steerIndex * ACCELERATION_LEVELS + accelIndex
        int action = 2 * CarlaFinerActionConverter.ACCELERATION_LEVELS + 3;
        var vehicleControl = CarlaFinerActionConverter.control(action);

        float expectedSteer = -1f + 2f * (2f / 6f); // linspace(-1,1,7)[2] = -1/3
        float expectedAccel = -1f + 2f * (3f / 6f); // linspace(-1,1,7)[3] = 0

        assertEquals(expectedSteer, vehicleControl.steer(), 1e-5f);
        assertEquals(Math.max(expectedAccel, 0f), vehicleControl.throttle(), 1e-5f);
        assertEquals(Math.max(-expectedAccel, 0f), vehicleControl.brake(), 1e-5f);
    }

    @Test
    void shouldEncodeAndDecodeAllFortyNineActionsAsBijection() {
        boolean[] seen = new boolean[CarlaFinerActionConverter.ACTION_COUNT];

        for (int steerIndex = 0; steerIndex < CarlaFinerActionConverter.STEER_LEVELS; steerIndex++) {
            for (int accelIndex = 0; accelIndex < CarlaFinerActionConverter.ACCELERATION_LEVELS; accelIndex++) {
                int action = steerIndex * CarlaFinerActionConverter.ACCELERATION_LEVELS + accelIndex;

                assertTrue(action >= 0 && action < CarlaFinerActionConverter.ACTION_COUNT,
                        "action fora de range: " + action);
                assertFalse(seen[action], "action duplicada: " + action);
                seen[action] = true;

                var vehicleControl = CarlaFinerActionConverter.control(action);

                float reconstructedAccel = vehicleControl.throttle() - vehicleControl.brake();

                float expectedSteer = -1f + 2f * steerIndex / (CarlaFinerActionConverter.STEER_LEVELS - 1);
                float expectedAccel = -1f + 2f * accelIndex / (CarlaFinerActionConverter.ACCELERATION_LEVELS - 1);

                assertEquals(expectedSteer, vehicleControl.steer(), 1e-5f,
                        "steer in wrong for action=" + action);
                assertEquals(expectedAccel, reconstructedAccel, 1e-5f,
                        "accel in wrong for action=" + action);
            }
        }

        for (int i = 0; i < seen.length; i++) {
            assertTrue(seen[i], "action not covered: " + i);
        }
    }

    @Test
    void shouldMapPositiveAccelToThrottle() {
        // accelIndex=6 -> accel=1 -> throttle=1, brake=0
        int action = 6;
        var vehicleControl = CarlaFinerActionConverter.control(action);
        assertEquals(1f, vehicleControl.throttle(), DELTA);
        assertEquals(0f, vehicleControl.brake(), DELTA);
    }

    @Test
    void shouldMapNegativeAccelToBrake() {
        // accelIndex=0 -> accel=-1 -> throttle=0, brake=1
        int action = 0;
        var vehicleControl = CarlaFinerActionConverter.control(action);
        assertEquals(0f, vehicleControl.throttle(), DELTA);
        assertEquals(1f, vehicleControl.brake(), DELTA);
    }

    @Test
    void shouldMapZeroAccelToCoasting() {
        // accelIndex=3 -> accel=0 -> throttle=0, brake=0
        int action = 3;
        var vehicleControl = CarlaFinerActionConverter.control(action);
        assertEquals(0f, vehicleControl.throttle(), DELTA);
        assertEquals(0f, vehicleControl.brake(), DELTA);
    }

    @Test
    void shouldNeverHaveThrottleAndBrakeSimultaneouslyPositive() {
        for (int action = 0; action < CarlaFinerActionConverter.ACTION_COUNT; ++action) {
            var vehicleControl = CarlaFinerActionConverter.control(action);
            boolean throttlePositive = vehicleControl.throttle() > 0f;
            boolean brakePositive    = vehicleControl.brake()    > 0f;
            assertFalse(throttlePositive && brakePositive,
                    "throttle and brake simultaneously positive in action=" + action);
        }
    }

    @Test
    void shouldAlwaysHaveThrottleMinusBrakeInMinusOneToOne() {
        for (int action = 0; action < CarlaFinerActionConverter.ACTION_COUNT; ++action) {
            var vehicleControl = CarlaFinerActionConverter.control(action);
            float accel = vehicleControl.throttle() - vehicleControl.brake();
            assertTrue(accel >= -1f - DELTA && accel <= 1f + DELTA,
                    "accel outside [-1,1] in action=" + action + ": " + accel);
        }
    }

    @Test
    void shouldHaveSteerInMinusOneToOneForAllActions() {
        for (int action = 0; action < CarlaFinerActionConverter.ACTION_COUNT; ++action) {
            float steer = CarlaFinerActionConverter.control(action).steer();
            assertTrue(steer >= -1f - DELTA && steer <= 1f + DELTA,
                    "steer outside [-1,1] in action=" + action + ": " + steer);
        }
    }

    @Test
    void shouldIncludeBothSteerExtremes() {
        assertEquals(-1f, CarlaFinerActionConverter.control(0).steer(), DELTA);
        int lastBlock = 6 * CarlaFinerActionConverter.ACCELERATION_LEVELS;
        assertEquals(1f, CarlaFinerActionConverter.control(lastBlock).steer(), DELTA);
    }

    @Test
    void shouldIncludeBothAccelExtremes() {
        // accelIndex=0 -> accel=-1 -> brake=1
        assertEquals(1f, CarlaFinerActionConverter.control(0).brake(), DELTA);
        // accelIndex=6 -> accel=1 -> throttle=1
        assertEquals(1f, CarlaFinerActionConverter.control(6).throttle(), DELTA);
    }

    @Test
    void shouldThrowOnNegativeAction() {
        assertThrows(IllegalArgumentException.class,
                () -> CarlaFinerActionConverter.control(-1));
    }

    @Test
    void shouldThrowOnActionEqualToActionCount() {
        assertThrows(IllegalArgumentException.class,
                () -> CarlaFinerActionConverter.control(CarlaFinerActionConverter.ACTION_COUNT));
    }

    @Test
    void shouldThrowOnActionGreaterThanActionCount() {
        assertThrows(IllegalArgumentException.class,
                () -> CarlaFinerActionConverter.control(CarlaFinerActionConverter.ACTION_COUNT + 100));
    }

    @Test
    void shouldAcceptAllValidActions() {
        for (int action = 0; action < CarlaFinerActionConverter.ACTION_COUNT; ++action) {
            var finalAction = action;
            assertDoesNotThrow(() -> CarlaFinerActionConverter.control(finalAction),
                    "valid action rejected: " + action);
        }
    }

    @Test
    void shouldAlwaysDisableHandBrakeAndReverse() {
        for (int action = 0; action < CarlaFinerActionConverter.ACTION_COUNT; ++action) {
            var vehicleControl = CarlaFinerActionConverter.control(action);
            assertFalse(vehicleControl.handBrake(), "handBrake must be false in action=" + action);
            assertFalse(vehicleControl.reverse(),   "reverse must be false in action=" + action);
        }
    }

    @Test
    void shouldReturnSameControlForSameAction() {
        for (int action = 0; action < CarlaFinerActionConverter.ACTION_COUNT; ++action) {
            var expected = CarlaFinerActionConverter.control(action);
            var actual = CarlaFinerActionConverter.control(action);
            assertEquals(expected.steer(),    actual.steer(), DELTA);
            assertEquals(expected.throttle(), actual.throttle(), DELTA);
            assertEquals(expected.brake(),    actual.brake(), DELTA);
            assertEquals(expected.handBrake(), actual.handBrake());
            assertEquals(expected.reverse(),  actual.reverse());
        }
    }
}
