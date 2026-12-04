package javaone.ask.store;

import java.util.List;
import java.util.Random;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * The page's map: every chunk vector projected onto the two principal components of the corpus (PCA), so the
 * 1024-dimensional embedding space can be drawn as a plane.
 *
 * <p>The components come from power iteration on the covariance {@code XᵀX} of the centred vectors, as two
 * TornadoVM {@link KernelContext} kernels on the GPU: {@code y = X v} (one thread per chunk) and {@code z = Xᵀ y}
 * (one thread per dimension). Each iteration moves 4 KB each way; the 39 MB matrix stays on the device. The second
 * component is the same iteration, kept orthogonal to the first on the host. Without a GPU it runs on the CPU.
 *
 * <p>It runs at every start-up: about 0.15 s on an RTX 4090, kernel compilation included.
 */
public final class Projection {

    static final int ITERATIONS = 40;

    /** Where and how long it took. */
    public record Report(String where, long millis, int iterations) {}

    private final float[] mean;
    private final float[] axis1;
    private final float[] axis2;
    /** x0, y0, x1, y1, ... for every chunk. */
    private final float[] points;
    public final Report report;

    private Projection(float[] mean, float[] axis1, float[] axis2, float[] points, Report report) {
        this.mean = mean;
        this.axis1 = axis1;
        this.axis2 = axis2;
        this.points = points;
        this.report = report;
    }

    /** The chunk positions: x0, y0, x1, y1, ... */
    public float[] points() {
        return points;
    }

    /** Where a new vector (the question) lands on the map. */
    public float[] project(float[] v) {
        float x = 0, y = 0;
        for (int j = 0; j < v.length; j++) {
            float c = v[j] - mean[j];
            x += c * axis1[j];
            y += c * axis2[j];
        }
        return new float[] {x, y};
    }

    // ---- the kernels

    /** y[i] = sum_j X[i, j] v[j]: one thread per row (chunk). */
    public static void rows(KernelContext ctx, FloatArray x, FloatArray v, FloatArray y, IntArray shape) {
        int i = ctx.globalIdx;
        int n = shape.get(0), d = shape.get(1);
        if (i < n) {
            float acc = 0f;
            int base = i * d;
            for (int j = 0; j < d; j++) acc += x.get(base + j) * v.get(j);
            y.set(i, acc);
        }
    }

    /** z[j] = sum_i X[i, j] y[i]: one thread per column (dimension); neighbouring threads read neighbouring floats. */
    public static void cols(KernelContext ctx, FloatArray x, FloatArray y, FloatArray z, IntArray shape) {
        int j = ctx.globalIdx;
        int n = shape.get(0), d = shape.get(1);
        if (j < d) {
            float acc = 0f;
            for (int i = 0; i < n; i++) acc += x.get(i * d + j) * y.get(i);
            z.set(j, acc);
        }
    }

    // ---- build

    public static Projection build(List<float[]> vectors, boolean gpu) {
        int n = vectors.size(), d = vectors.get(0).length;
        long t0 = System.nanoTime();
        float[] mean = new float[d];
        for (float[] v : vectors) for (int j = 0; j < d; j++) mean[j] += v[j];
        for (int j = 0; j < d; j++) mean[j] /= n;
        float[] centred = new float[n * d];
        for (int i = 0; i < n; i++) {
            float[] v = vectors.get(i);
            for (int j = 0; j < d; j++) centred[i * d + j] = v[j] - mean[j];
        }
        float[][] axes = null;
        String where = "CPU";
        if (gpu) {
            try {
                axes = gpuAxes(centred, n, d);
                where = "GPU";
            } catch (Throwable t) {
                System.err.println("PCA on the GPU failed, using the CPU: " + t);
            }
        }
        if (axes == null) axes = cpuAxes(centred, n, d);
        float[] points = new float[n * 2];
        for (int i = 0; i < n; i++) {
            float x = 0, y = 0;
            for (int j = 0; j < d; j++) {
                float c = centred[i * d + j];
                x += c * axes[0][j];
                y += c * axes[1][j];
            }
            points[2 * i] = x;
            points[2 * i + 1] = y;
        }
        long ms = (System.nanoTime() - t0) / 1_000_000;
        return new Projection(mean, axes[0], axes[1], points, new Report(where, ms, ITERATIONS));
    }

    private static float[][] gpuAxes(float[] centred, int n, int d) {
        FloatArray x = FloatArray.fromArray(centred);
        FloatArray v = new FloatArray(d), y = new FloatArray(n), z = new FloatArray(d);
        IntArray shape = IntArray.fromElements(n, d);
        KernelContext ctx = new KernelContext();
        TaskGraph tg = new TaskGraph("pca")
                .transferToDevice(DataTransferMode.FIRST_EXECUTION, x, shape)
                .transferToDevice(DataTransferMode.EVERY_EXECUTION, v)
                .task("rows", Projection::rows, ctx, x, v, y, shape)
                .task("cols", Projection::cols, ctx, x, y, z, shape)
                .transferToHost(DataTransferMode.EVERY_EXECUTION, z);
        GridScheduler grid = new GridScheduler();
        WorkerGrid1D rowGrid = new WorkerGrid1D(roundUp(n, 128));
        rowGrid.setLocalWork(128, 1, 1);
        WorkerGrid1D colGrid = new WorkerGrid1D(roundUp(d, 128));
        colGrid.setLocalWork(128, 1, 1);
        grid.addWorkerGrid("pca.rows", rowGrid);
        grid.addWorkerGrid("pca.cols", colGrid);
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(tg.snapshot())) {
            plan.withGridScheduler(grid);
            float[][] axes = new float[2][];
            for (int k = 0; k < 2; k++) {
                float[] a = start(d, k);
                for (int it = 0; it < ITERATIONS; it++) {
                    for (int j = 0; j < d; j++) v.set(j, a[j]);
                    plan.execute();
                    for (int j = 0; j < d; j++) a[j] = z.get(j);
                    if (k == 1) orthogonalise(a, axes[0]);
                    normalise(a);
                }
                axes[k] = a;
            }
            return axes;
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    private static float[][] cpuAxes(float[] centred, int n, int d) {
        float[][] axes = new float[2][];
        float[] y = new float[n];
        for (int k = 0; k < 2; k++) {
            float[] a = start(d, k);
            for (int it = 0; it < ITERATIONS; it++) {
                for (int i = 0; i < n; i++) {
                    float acc = 0;
                    for (int j = 0; j < d; j++) acc += centred[i * d + j] * a[j];
                    y[i] = acc;
                }
                float[] z = new float[d];
                for (int i = 0; i < n; i++) for (int j = 0; j < d; j++) z[j] += centred[i * d + j] * y[i];
                if (k == 1) orthogonalise(z, axes[0]);
                normalise(z);
                a = z;
            }
            axes[k] = a;
        }
        return axes;
    }

    private static float[] start(int d, int k) {
        Random r = new Random(42 + k);
        float[] a = new float[d];
        for (int j = 0; j < d; j++) a[j] = (float) r.nextGaussian();
        normalise(a);
        return a;
    }

    private static void orthogonalise(float[] a, float[] b) {
        float dot = 0;
        for (int j = 0; j < a.length; j++) dot += a[j] * b[j];
        for (int j = 0; j < a.length; j++) a[j] -= dot * b[j];
    }

    private static void normalise(float[] a) {
        double s = 0;
        for (float f : a) s += f * f;
        float inv = (float) (1 / Math.sqrt(Math.max(s, 1e-30)));
        for (int j = 0; j < a.length; j++) a[j] *= inv;
    }

    private static int roundUp(int x, int m) {
        return (x + m - 1) / m * m;
    }
}
