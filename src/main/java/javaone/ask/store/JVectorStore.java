package javaone.ask.store;

import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.SearchResult;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.gpu.TornadoGraphBuildAccelerator;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import java.util.PriorityQueue;

/**
 * The vector index: a JVector graph over the chunk embeddings, built on the GPU by jvector-gpu (cuVS NN-Descent
 * candidates + TornadoVM diversity pruning) and searched by JVector on the CPU.
 *
 * <p>The embeddings themselves are a flat float32 file ({@code vectors.f32}: int n, int dim, then n x dim floats,
 * little-endian), written once by the indexer; the graph is rebuilt from them at start-up, which on the GPU takes
 * a moment and is part of the show.
 */
public final class JVectorStore {

    private static final VectorTypeSupport VTS = VectorizationProvider.getInstance().getVectorTypeSupport();
    static final VectorSimilarityFunction SIM = VectorSimilarityFunction.DOT_PRODUCT;   // vectors are L2-normalised

    public record Hit(int ordinal, float score) {}

    /** Where and how long the graph took to build. */
    public record BuildReport(String where, long millis, int size, int dimension, String detail) {}

    private final RandomAccessVectorValues vectors;
    private final ImmutableGraphIndex graph;
    public final BuildReport report;

    private JVectorStore(RandomAccessVectorValues vectors, ImmutableGraphIndex graph, BuildReport report) {
        this.vectors = vectors;
        this.graph = graph;
        this.report = report;
    }

    /** Builds the graph over {@code vecs}: on the GPU when jvector-gpu can, else JVector's CPU build. */
    public static JVectorStore build(List<float[]> vecs, boolean gpu) {
        int dim = vecs.get(0).length;
        List<VectorFloat<?>> list = new ArrayList<>(vecs.size());
        for (float[] v : vecs) list.add(VTS.createFloatVector(v));
        var ravv = new ListRandomAccessVectorValues(list, dim);
        long t0 = System.nanoTime();
        var builder = new GraphIndexBuilder(BuildScoreProvider.randomAccessScoreProvider(ravv, SIM), dim, 32, 100, 1.2f, 1.2f, true, true);
        String where;
        String detail;
        var accelerator = new TornadoGraphBuildAccelerator();
        if (gpu && accelerator.supports(builder, ravv, SIM)) {
            accelerator.build(builder, ravv, SIM);
            builder.cleanup();
            where = "GPU";
            detail = "cuVS NN-Descent candidates + TornadoVM pruning kernels (jvector-gpu)";
        } else {
            builder.build(ravv);
            where = "CPU";
            detail = gpu ? "jvector-gpu declined (see log): JVector CPU build" : "JVector CPU build";
        }
        long ms = (System.nanoTime() - t0) / 1_000_000;
        return new JVectorStore(ravv, builder.getGraph(), new BuildReport(where, ms, vecs.size(), dim, detail));
    }

    /** The top {@code k} chunks for an L2-normalised query vector. */
    public List<Hit> search(float[] query, int k) {
        SearchResult r = GraphSearcher.search(VTS.createFloatVector(query), k, vectors, SIM, graph, Bits.ALL);
        List<Hit> hits = new ArrayList<>();
        for (var ns : r.getNodes()) hits.add(new Hit(ns.node, ns.score));
        return hits;
    }

    /**
     * The path a best-first search takes through the graph to {@code query}, for the page's map: greedy descent
     * through the upper layers, then the beam on layer 0, as edges (from, to, level) in the order the nodes are
     * expanded. It follows the same graph and similarity as {@link #search}, but is a separate walk for display;
     * the search the app times is JVector's own {@link GraphSearcher}.
     */
    public record Trace(List<int[]> hops, int visited) {}

    public Trace trace(float[] query, int beam, int maxHops) {
        VectorFloat<?> q = VTS.createFloatVector(query);
        List<int[]> hops = new ArrayList<>();
        BitSet seen = new BitSet(vectors.size());
        int visited = 0;
        try (var view = graph.getView()) {
            var entry = view.entryNode();
            int cur = entry.node;
            float curScore = SIM.compare(q, vectors.getVector(cur));
            seen.set(cur);
            visited++;
            for (int level = entry.level; level > 0; level--) {
                boolean moved = true;
                while (moved) {
                    moved = false;
                    int from = cur;
                    for (var it = view.getNeighborsIterator(level, from); it.hasNext(); ) {
                        int nb = it.nextInt();
                        visited++;
                        float sc = SIM.compare(q, vectors.getVector(nb));
                        if (sc > curScore) {
                            cur = nb;
                            curScore = sc;
                            moved = true;
                        }
                    }
                    if (moved) hops.add(new int[] {from, cur, level});
                }
            }
            // layer 0: candidates best-first, results keep the best `beam`
            int[] parent = new int[vectors.size()];
            java.util.Arrays.fill(parent, -1);
            PriorityQueue<float[]> cand = new PriorityQueue<>((a, b) -> Float.compare(b[0], a[0]));
            PriorityQueue<float[]> best = new PriorityQueue<>((a, b) -> Float.compare(a[0], b[0]));
            cand.add(new float[] {curScore, cur});
            best.add(new float[] {curScore, cur});
            boolean[] expanded = new boolean[vectors.size()];
            while (!cand.isEmpty()) {
                float[] c = cand.poll();
                if (best.size() >= beam && c[0] < best.peek()[0]) break;
                int node = (int) c[1];
                if (expanded[node]) continue;
                expanded[node] = true;
                if (parent[node] >= 0 && hops.size() < maxHops) hops.add(new int[] {parent[node], node, 0});
                for (var it = view.getNeighborsIterator(0, node); it.hasNext(); ) {
                    int nb = it.nextInt();
                    if (seen.get(nb)) continue;
                    seen.set(nb);
                    visited++;
                    float sc = SIM.compare(q, vectors.getVector(nb));
                    if (best.size() < beam || sc > best.peek()[0]) {
                        parent[nb] = node;
                        cand.add(new float[] {sc, nb});
                        best.add(new float[] {sc, nb});
                        if (best.size() > beam) best.poll();
                    }
                }
            }
        } catch (IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
        return new Trace(hops, visited);
    }

    /** The similarity the search ranks by (JVector's dot product, (1 + dot) / 2), of the query and one vector. */
    public float score(float[] query, int ordinal) {
        return SIM.compare(VTS.createFloatVector(query), vectors.getVector(ordinal));
    }

    public int size() {
        return vectors.size();
    }

    // ---- the vectors file

    public static void write(Path file, List<float[]> vecs) throws IOException {
        int n = vecs.size(), dim = vecs.get(0).length;
        ByteBuffer buf = ByteBuffer.allocate(Math.toIntExact(8 + (long) n * dim * 4)).order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(n).putInt(dim);
        for (float[] v : vecs) for (float x : v) buf.putFloat(x);
        Files.write(file, buf.array());
    }

    public static List<float[]> read(Path file) throws IOException {
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.READ)) {
            ByteBuffer buf = ch.map(FileChannel.MapMode.READ_ONLY, 0, ch.size()).order(ByteOrder.LITTLE_ENDIAN);
            int n = buf.getInt(), dim = buf.getInt();
            List<float[]> out = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                float[] v = new float[dim];
                for (int j = 0; j < dim; j++) v[j] = buf.getFloat();
                out.add(v);
            }
            return out;
        }
    }
}
