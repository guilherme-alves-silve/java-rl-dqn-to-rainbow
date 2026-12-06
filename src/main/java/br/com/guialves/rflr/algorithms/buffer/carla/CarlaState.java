package br.com.guialves.rflr.algorithms.buffer.carla;

import ai.djl.ndarray.NDArray;

public record CarlaState(NDArray image,
                         NDArray lidar,
                         NDArray sensor) implements AutoCloseable {
    @Override
    public void close() {
        image.close();
        lidar.close();
        sensor.close();
    }
}
