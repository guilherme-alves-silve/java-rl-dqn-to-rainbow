package br.com.guialves.rflr.execs.carla;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.opencv.global.opencv_core;
import org.bytedeco.opencv.global.opencv_dnn;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Scalar;
import org.bytedeco.opencv.opencv_core.Size;

import javax.annotation.concurrent.NotThreadSafe;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.namedAs;

/**
 * Converts the raw BGRA frame of the camera into the RGB tensor of the
 * observation.
 * The OpenCV conversion of a camera frame, backed by the JavaCPP presets.
 *
 * <p>The pipeline is the one of {@code cv::dnn::blobFromImage}, which is
 * the standard way of turning an image into a (Number Channes Height Width) NCHW blob:</p>
 * <ol>
 *   <li>the BGRA bytes of the frame are copied into a native buffer;</li>
 *   <li>{@code cvtColor} turns BGRA into RGB, with the SIMD
 *       implementation of OpenCV;</li>
 *   <li>{@code blobFromImage} scales the pixels to {@code [0, 1]} and
 *       writes them in the planar layout, which is exactly the
 *       {@code (3, height, width)} layout of the observation.</li>
 * </ol>
 *
 * <p>The blob lives in native memory and is handed to the deep learning
 * engine as a direct buffer, so the tensor is built without the intermediate
 * Java array of the pure Java implementation.</p>
 *
 * <p>Remember that this code is not thread-safe, the main
 * reason for this actual implementation is to make execution faster,
 * and avoid memory copy as much as possible.</p>
 *
 * Reference implementation:
 *  <a href="https://stackoverflow.com/questions/37419586/trouble-converting-packed-bgra-image-buffer-to-rgb-with-opencv-in-python">
 *      trouble-converting-packed-bgra-image-buffer-to-rgb-with-opencv-in-python</a>
 */
@NotThreadSafe
public class CarlaFrameConverter {

    private static final double SCALE = 1.0 / 255.0;

    private final int height;
    private final int width;
    private final BytePointer source;
    private final Mat bgra;
    private final Mat rgb;
    private final Mat blob;

    /**
     * Creates the converter for a given frame size.
     *
     * @param height the height of the frames, in pixels
     * @param width  the width of the frames, in pixels
     */
    public CarlaFrameConverter(int height, int width) {
        this.height = height;
        this.width = width;
        this.source = new BytePointer((long) height * width * 4L);
        this.bgra = new Mat(height, width, opencv_core.CV_8UC4, source);
        this.rgb = new Mat();
        this.blob = new Mat(new int[]{1, 3, height, width}, opencv_core.CV_32FC1);
    }

    /**
     * Converts one camera frame into the planar RGB tensor.
     *
     * @param sub the manager that owns the result
     * @param bgra    the raw BGRA pixels, {@code height * width * 4} bytes
     * @param height  the height of the frame, in pixels
     * @param width   the width of the frame, in pixels
     * @return the {@code (3, height, width)} tensor, normalized to {@code [0, 1]}
     */
    public NDArray convert(NDManager sub, byte[] bgra, int height, int width) {
        if (height != this.height || width != this.width) {
            throw new IllegalArgumentException("The frame is %dx%d but the converter was built for %dx%d!"
                    .formatted(width, height, this.width, this.height));
        }

        source.put(bgra);
        opencv_imgproc.cvtColor(this.bgra, rgb, opencv_imgproc.COLOR_BGRA2RGB);
        opencv_dnn.blobFromImage(rgb, blob, SCALE, new Size(width, height),
                new Scalar(), false, false, opencv_core.CV_32F);

        // The blob is a continuous (1, 3, height, width) matrix,
        // so it's a planar tensor in the memory.
        long bytes = 3L * height * width * Float.BYTES;
        var buffer = blob.data().limit(bytes).asByteBuffer();
        var array = sub.create(buffer, new Shape(3, height, width), DataType.FLOAT32);
        array.attach(sub);
        return namedAs(array, "c-f-to-arr");
    }
}
