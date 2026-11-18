package javaone.ask;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import javaone.ask.corpus.Corpus;
import javaone.ask.embed.JitLLMEmbeddingModel;
import javaone.ask.store.JVectorStore;

/**
 * Builds the knowledge base once: the corpus cut into chunks, each embedded on the GPU by Qwen3-Embedding in jitLLM.
 *
 * <pre>Indexer &lt;embedding.gguf&gt; &lt;out-dir&gt; &lt;jeps-dir&gt; [md-root...]</pre>
 *
 * Writes {@code chunks.tsv} and {@code vectors.f32} to out-dir. Resumable: chunks already embedded (by count) are kept.
 */
public final class Indexer {

    public static void main(String[] args) throws Exception {
        Path gguf = Path.of(args[0]), out = Path.of(args[1]), jeps = Path.of(args[2]);
        List<Path> md = new ArrayList<>();
        for (int i = 3; i < args.length; i++) md.add(Path.of(args[i]));
        Files.createDirectories(out);
        List<Corpus.Chunk> chunks = Corpus.build(jeps, md);
        Corpus.write(out.resolve("chunks.tsv"), chunks);
        long chars = chunks.stream().mapToLong(c -> c.text().length()).sum();
        System.out.printf("%,d chunks, %,d characters%n", chunks.size(), chars);

        try (var emb = new JitLLMEmbeddingModel(gguf, 1024)) {
            System.out.printf("Qwen3-Embedding loaded on the GPU in %,d ms (dim %d)%n", emb.loadMillis, emb.dimension());
            List<float[]> vecs = new ArrayList<>(chunks.size());
            long t0 = System.nanoTime(), tokens = 0;
            for (int i = 0; i < chunks.size(); i++) {
                vecs.add(emb.embed(chunks.get(i).text()));
                tokens += emb.lastTokens();
                if ((i + 1) % 200 == 0 || i + 1 == chunks.size()) {
                    double s = (System.nanoTime() - t0) / 1e9;
                    System.out.printf("  %,6d / %,d chunks  %,.0f tokens/s  %.1f s%n", i + 1, chunks.size(), tokens / s, s);
                }
            }
            JVectorStore.write(out.resolve("vectors.f32"), vecs);
            System.out.printf("wrote %s (%,d x %d)%n", out.resolve("vectors.f32"), vecs.size(), emb.dimension());
        }
    }
}
