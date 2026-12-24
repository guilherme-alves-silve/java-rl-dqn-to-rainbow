package br.com.guialves.rflr.gymnasium4j;

import br.com.guialves.rflr.python.numpy.NumPyByteBuffer;
import lombok.Cleanup;
import lombok.Getter;
import lombok.experimental.Accessors;
import lombok.extern.slf4j.Slf4j;
import org.bytedeco.cpython.PyObject;

import java.util.Arrays;

import static br.com.guialves.rflr.python.PythonDataStructures.*;
import static br.com.guialves.rflr.python.PythonRuntime.*;
import static br.com.guialves.rflr.python.PythonTypeChecks.isPyNull;
import static br.com.guialves.rflr.python.PythonTypeChecks.isSequence;
import static java.util.Objects.requireNonNull;
import static org.bytedeco.cpython.global.python.PyFloat_AsDouble;

/**
 * Represent the <code>gymnasium.spaces</code>, it can be Box, Discrete and other.
 * <a href="https://gymnasium.farama.org/api/spaces/fundamental/">...</a>
 */
@Slf4j
public enum ActionSpaceType {
    DISCRETE {
        @Override
        public ActionResult get(long value) {
            return new ActionResult(pyLong(value), this);
        }

        @Override
        public ActionResult get(int value) {
            return new ActionResult(pyLong(value), this);
        }
    },
    BOX {
        @Override
        public ActionResult get(double value) {
            return new ActionResult(pyDouble(value), this);
        }

        @Override
        public ActionResult get(double[] values) {
            return new ActionResult(pyList(values), this);
        }

        @Override
        public ActionResult get(float[] values) {
            return new ActionResult(pyList(values), this);
        }
    },
    MULTI_DISCRETE {
        @Override
        public ActionResult get(int[] values) {
            return new ActionResult(pyList(values), this);
        }

        @Override
        public ActionResult get(long[] values) {
            return new ActionResult(pyList(values), this);
        }
    },
    MULTI_BINARY {
        @Override
        public ActionResult get(boolean[] values) {
            return new ActionResult(pyList(values), this);
        }

        /**
         * accept ints and convert to binary
         */
        @Override
        public ActionResult get(int[] values) {
            return new ActionResult(pyList(values), this);
        }
    },
    TEXT {
        @Override
        public ActionResult get(String value) {
            return new ActionResult(pyStr(value), this);
        }
    },
    UNKNOWN {
        @Override
        public ActionResult convert(PyObject obj) {
            throw new UnsupportedOperationException("UNKNOWN Unsupported PyObject type!");
        }
    };

    static ActionSpaceType detectActionSpaceType(PyObject pyActionSpace) {
        @Cleanup var pySpaceClass = attr(pyActionSpace, "__class__");
        @Cleanup var pyClassName = attr(pySpaceClass, "__name__");

        String name = requireNonNull(toStr(pyClassName, "pyClassName"),
                "pyClassName cannot be null!");

        return switch (name) {
            case "Discrete" -> ActionSpaceType.DISCRETE;
            case "Box" -> ActionSpaceType.BOX;
            case "MultiDiscrete" -> ActionSpaceType.MULTI_DISCRETE;
            case "MultiBinary" -> ActionSpaceType.MULTI_BINARY;
            case "Text" -> ActionSpaceType.TEXT;
            default -> ActionSpaceType.UNKNOWN;
        };
    }

    public ActionResult convert(PyObject obj) {
        return new ActionResult(obj, this);
    }

    public ActionResult get(int value) {
        throw new UnsupportedOperationException("get(int) for \"%s\" is not supported!".formatted(this.name()));
    }

    public ActionResult get(long value) {
        throw new UnsupportedOperationException("get(long) for \"%s\" is not supported!".formatted(this.name()));
    }

    public ActionResult get(double value) {
        throw new UnsupportedOperationException("get(double) for \"%s\" is not supported!".formatted(this.name()));
    }

    public ActionResult get(float value) {
        throw new UnsupportedOperationException("get(float) for \"%s\" is not supported!".formatted(this.name()));
    }

    public ActionResult get(String value) {
        throw new UnsupportedOperationException("get(String) for \"%s\" is not supported!".formatted(this.name()));
    }

    public ActionResult get(int[] values) {
        throw new UnsupportedOperationException("get(int[]) for \"%s\" is not supported!".formatted(this.name()));
    }

    public ActionResult get(long[] values) {
        throw new UnsupportedOperationException("get(long[]) for \"%s\" is not supported!".formatted(this.name()));
    }

    public ActionResult get(double[] values) {
        throw new UnsupportedOperationException("get(double[]) for \"%s\" is not supported!".formatted(this.name()));
    }

    public ActionResult get(float[] values) {
        throw new UnsupportedOperationException("get(float[]) for \"%s\" is not supported!".formatted(this.name()));
    }

    public ActionResult get(boolean[] values) {
        throw new UnsupportedOperationException("get(boolean[]) for \"%s\" is not supported!".formatted(this.name()));
    }

    @Accessors(fluent = true)
    public static class ActionResult implements AutoCloseable {

        private static final String EX_DISCRETE_MSG = "Expected list for MULTI_DISCRETE";

        // I don't want to expose this, to avoid crashes
        final PyObject pyObj;
        /**
         * The value of a result that does not come from Python, e.g. an action
         * produced by a native (non-Python) environment. It is {@code null}
         * for every result backed by a {@code PyObject}.
         */
        private final Object nativeValue;
        @Getter
        final ActionSpaceType spaceType;

        private boolean closed = false;

        ActionResult(PyObject pyObj, ActionSpaceType spaceType) {
            this(pyObj, null, spaceType);
        }

        ActionResult(PyObject pyObj, Object nativeValue, ActionSpaceType spaceType) {
            this.pyObj = pyObj;
            this.nativeValue = nativeValue;
            this.spaceType = spaceType;
        }

        /**
         * Creates an action result that carries a plain Java value, without
         * any Python object behind it.
         *
         * <p>Native environments (such as the CARLA simulator) do not run
         * inside CPython, so they cannot build a {@code PyObject}. This
         * factory keeps the very same {@code ActionResult} contract for them:
         * the value can be read with {@link #value()} and {@link #valueAs(Class)}
         * and the result is closed like any other one.</p>
         *
         * @param spaceType the type of the space the value belongs to
         * @param value     the value, e.g. a {@code Long} for a discrete action
         * @return the action result
         */
        public static ActionResult nativeResult(ActionSpaceType spaceType, Object value) {
            return new ActionResult(null, value, spaceType);
        }

        /**
         * Close this ActionResult and release the underlying Python object reference.
         * After closing, the object is no longer valid for value extraction.
         *
         * @throws IllegalStateException if the ActionResult is already closed
         */
        @Override
        public void close() {
            if (closed) {
                throw new IllegalStateException("ActionResult already closed!");
            }

            if (pyObj != null) {
                refDecSafe(pyObj);
            }
            closed = true;
        }

        public ActionResult duplicate() {
            if (closed) {
                throw new IllegalStateException("Cannot duplicate a closed ActionResult!");
            }

            if (nativeValue != null) {
                return new ActionResult(null, nativeValue, spaceType);
            }

            if (isPyNull(pyObj)) {
                throw new IllegalStateException(
                        "Cannot duplicate: PyObject is null or invalid.");
            }

            incRef(pyObj);
            return new ActionResult(pyObj, spaceType);
        }

        /**
         * Check if this ActionResult has been closed.
         *
         * @return true if closed, false otherwise
         */
        public boolean closed() {
            return closed;
        }

        /**
         * Check if this object is still valid (has references to the underlying Python object).
         *
         * @return true if the object is not closed and the Python object is still valid
         */
        public boolean valid() {
            if (nativeValue != null) {
                return !closed;
            }
            return !closed && pyObj != null && !pyObj.isNull() && refCount(pyObj) > 0;
        }

        /**
         * Extract the value from the underlying Python object based on the space type.
         * Returns the appropriate Java type:
         * - DISCRETE: Long
         * - BOX (scalar): Double
         * - BOX (array): double[]
         * - MULTI_DISCRETE: int[] or long[]
         * - MULTI_BINARY: boolean[]
         * - TEXT: String
         *
         * @param <T> the expected return type
         * @return the extracted value
         * @throws IllegalStateException if the ActionResult is closed or the Python object is invalid
         * @throws UnsupportedOperationException if extraction is not supported for the space type
         */
        @SuppressWarnings("unchecked")
        public <T> T value() {
            if (closed) {
                throw new IllegalStateException("Cannot access value of closed ActionResult!");
            }

            if (nativeValue != null) {
                return (T) nativeValue;
            }

            if (isPyNull(pyObj)) {
                throw new IllegalStateException("PyObject is null or invalid!");
            }

            return (T) switch (spaceType) {
                case DISCRETE -> toLong(pyObj);
                case BOX -> extractBoxValue(pyObj);
                case MULTI_DISCRETE -> extractMultiDiscreteValue(pyObj);
                case MULTI_BINARY -> toBoolArray(pyObj);
                case TEXT -> toStr(pyObj);
                case UNKNOWN -> throw new UnsupportedOperationException(
                        "Cannot extract value from UNKNOWN space type"
                );
            };
        }

        /**
         * Extract value as a specific type with type checking.
         *
         * @param <T> the expected type
         * @param clazz the expected class type
         * @return the value cast to the expected type
         * @throws IllegalStateException if the ActionResult is closed
         * @throws ClassCastException if the value is not of the expected type
         */
        @SuppressWarnings("unchecked")
        public <T> T valueAs(Class<T> clazz) {
            Object value = value();
            if (value == null) {
                return null;
            }

            Class<T> targetType = clazz;
            if (clazz.isPrimitive()) {
                targetType = (Class<T>) primitiveToWrapper(clazz);
            }

            if (!targetType.isInstance(value)) {
                throw new ClassCastException(
                        "Expected %s but got %s".formatted(targetType.getName(), value.getClass().getName())
                );
            }

            return targetType.cast(value);
        }

        private Class<?> primitiveToWrapper(Class<?> primitive) {
            if (int.class == primitive) return Integer.class;
            if (long.class == primitive) return Long.class;
            if (float.class == primitive) return Float.class;
            if (double.class == primitive) return Double.class;
            if (boolean.class == primitive) return Boolean.class;
            if (byte.class == primitive) return Byte.class;
            if (short.class == primitive) return Short.class;
            if (char.class == primitive) return Character.class;
            throw new IllegalArgumentException("Unknown primitive: " + primitive);
        }

        private Object extractBoxValue(PyObject obj) {
            if (isSequence(obj)) {
                return NumPyByteBuffer.toDoubleArray(obj);
            }

            return PyFloat_AsDouble(obj);
        }

        private Object extractMultiDiscreteValue(PyObject obj) {
            if (!isSequence(obj)) {
                throw new IllegalStateException(EX_DISCRETE_MSG);
            }

            return toLongArray(obj);
        }

        /**
         * Get a string representation of the value for debugging.
         * Returns "[closed]" if the object is closed, or an error message if value extraction fails.
         *
         * @return string representation of the value
         */
        public String valueToString() {
            if (closed) {
                return "[closed]";
            }

            try {
                Object value = value();
                return switch (value) {
                    case null -> "null";
                    case int[] arr -> Arrays.toString(arr);
                    case long[] arr -> Arrays.toString(arr);
                    case double[] arr -> Arrays.toString(arr);
                    case float[] arr -> Arrays.toString(arr);
                    case boolean[] arr -> Arrays.toString(arr);
                    default -> value.toString();
                };

            } catch (Exception e) {
                return "[error: " + e.getMessage() + "]";
            }
        }

        public long sizeIfMulti() {
            if (null == pyObj) return -1L;
            if (isSequence(pyObj)) return getSequenceSize(pyObj);
            return -1L;
        }

        public ActionResult toDiscrete(int idxEnv) {
            if (closed) throw new IllegalArgumentException("Already closed! idxEnv = " + idxEnv);
            if (null == pyObj) {
                throw new IllegalStateException("A native action result cannot be split into discrete actions!");
            }
            if (!isSequence(pyObj)) throw new IllegalStateException(EX_DISCRETE_MSG);
            // TODO: Check memory leak of parent pyObj (that is a list)
            var discretePyObj = getItem(pyObj, idxEnv);
            return new ActionResult(discretePyObj, ActionSpaceType.DISCRETE);
        }

        @Override
        public String toString() {
            return "ActionResult{" +
                    "spaceType=" + spaceType +
                    ", value=" + valueToString() +
                    ", closed=" + closed +
                    ", valid=" + valid() +
                    '}';
        }
    }
}
