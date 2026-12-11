package br.com.guialves.rflr.djlutils;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import lombok.Cleanup;
import lombok.extern.slf4j.Slf4j;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.namedAs;

@Slf4j
public class DJLFunctions {

    private static final NDManager DJL_MGR;

    static {
        DJL_MGR = namedAs(NDManager.newBaseManager(Device.cpu()), "DJLFunctions_DJL_MGR");
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            try {
                DJL_MGR.close();
            } catch (Exception ex) {
                log.error("The DJL_MGR from DJLFunctions, failed to be closed:", ex);
            }
        }));
    }

    private DJLFunctions() {
        throw new IllegalStateException("No DJLFunctions!");
    }

    /**
     * Builds the values of a dimension, evenly spread between its bounds.
     *
     * @param start the lowest value
     * @param stop  the highest value
     * @param num   the number of values
     * @return the values of the dimension
     */
    public static float[] linspace(float start, float stop, int num) {
        @Cleanup var sub = DJL_MGR.newSubManager();
        return sub.linspace(start, stop, num).toFloatArray();
    }
}
