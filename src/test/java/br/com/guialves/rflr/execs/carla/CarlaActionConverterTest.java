package br.com.guialves.rflr.execs.carla;

import br.com.guialves.rflr.execs.carla.space.CarlaActionConverter;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class CarlaActionConverterTest {

    @Test
    void shouldExposeTheDiscreteActionSpace() {
        assertEquals(10, CarlaActionConverter.ACTION_COUNT);
        assertEquals(-1f, CarlaActionConverter.steer(0));
        assertEquals(0f, CarlaActionConverter.steer(3));
        assertEquals(1f, CarlaActionConverter.steer(8));
        assertEquals(0f, CarlaActionConverter.throttle(0));
        assertEquals(1f, CarlaActionConverter.throttle(2));
        // the braking action steers straight and applies no throttle
        assertEquals(0f, CarlaActionConverter.steer(CarlaActionConverter.BRAKE_ACTION));
        assertEquals(0f, CarlaActionConverter.throttle(CarlaActionConverter.BRAKE_ACTION));
        assertEquals(0.5f, CarlaActionConverter.brake(CarlaActionConverter.BRAKE_ACTION));
    }
}
