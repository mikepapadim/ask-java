package javaone.ask.corpus;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import java.util.regex.*;
import java.util.stream.Stream;

/**
 * The documents the app answers from, cut into chunks that carry where they came from (for citations):
 * OpenJDK JEP pages (HTML), plus Markdown docs (TornadoVM, jitLLM). Plain Java, no libraries.
 */
public final class Corpus {

    /** One retrievable piece of text. */
    public record Chunk(int id, String source, String title, String url, String text) {}

    static final int TARGET = 900, OVERLAP = 150;

    private Corpus() {}

    /** Chunks of every JEP page in jeps/ and every .md file under the other roots. */
    public static List<Chunk> build(Path jeps, List<Path> mdRoots) throws IOException {
        List<Chunk> out = new ArrayList<>();
        if (Files.isDirectory(jeps)) {
            try (Stream<Path> files = Files.list(jeps)) {
                for (Path p : files.filter(f -> f.getFileName().toString().matches("\\d+\\.html")).sorted().toList()) {
                    String html = Files.readString(p);
                    String n = p.getFileName().toString().replace(".html", "");
                    String title = jepTitle(html, n);
                    String text = htmlText(jepBody(html));
                    if (text.length() < 200) continue;
                    cut("JEP " + n, title, "https://openjdk.org/jeps/" + n, text, out);
                }
            }
        }
        for (Path root : mdRoots) {
            if (!Files.isDirectory(root)) continue;
            try (Stream<Path> files = Files.walk(root, 4)) {
                for (Path p : files.filter(f -> f.toString().endsWith(".md")).sorted().toList()) {
                    String text = Files.readString(p).replaceAll("```[\\s\\S]*?```", " ").replaceAll("[#*`>|]", " ").replaceAll("\\s+", " ").strip();
                    if (text.length() < 300) continue;
                    String title = root.getFileName() + "/" + root.relativize(p);
                    cut(title, title, p.toString(), text, out);
                }
            }
        }
        return out;
    }

    static String jepTitle(String html, String n) {
        Matcher m = Pattern.compile("<title>(.*?)</title>", Pattern.DOTALL).matcher(html);
        return m.find() ? unescape(m.group(1)).replaceAll("\\s+", " ").strip() : "JEP " + n;
    }

    /** The JEP text: from the Summary on, without the navigation. */
    static String jepBody(String html) {
        int i = html.indexOf(">Summary<");
        return i > 0 ? html.substring(i) : html;
    }

    static String htmlText(String html) {
        String t = html.replaceAll("(?is)<(script|style|nav|header|footer)[^>]*>.*?</\\1>", " ")
                .replaceAll("(?i)<(br|p|li|h[1-6]|pre|tr)[^>]*>", "\n")
                .replaceAll("<[^>]+>", " ");
        return unescape(t).replaceAll("[ \\t\\x0B\\f\\r]+", " ").replaceAll("\\s*\\n\\s*", "\n").replaceAll("\n{2,}", "\n").strip();
    }

    static String unescape(String s) {
        return s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&nbsp;", " ").replace("&amp;", "&");
    }

    /** ~900-character chunks on sentence or line boundaries, overlapping by ~150, each prefixed with its title. */
    static void cut(String source, String title, String url, String text, List<Chunk> out) {
        int start = 0;
        while (start < text.length()) {
            int end = Math.min(text.length(), start + TARGET);
            if (end < text.length()) {
                int cut = Math.max(text.lastIndexOf(". ", end), text.lastIndexOf('\n', end));
                if (cut > start + TARGET / 2) end = cut + 1;
            }
            String body = text.substring(start, end).strip();
            if (body.length() > 80) out.add(new Chunk(out.size(), source, title, url, title + "\n" + body));
            if (end >= text.length()) break;
            start = Math.max(end - OVERLAP, start + 1);
        }
    }

    /** chunks.tsv: id, source, title, url, text (tabs to spaces, backslash and newline escaped). */
    public static void write(Path tsv, List<Chunk> chunks) throws IOException {
        StringBuilder sb = new StringBuilder();
        for (Chunk c : chunks) {
            sb.append(c.id()).append('\t').append(c.source()).append('\t').append(c.title().replace('\t', ' ')).append('\t').append(c.url()).append('\t')
                    .append(c.text().replace("\\", "\\\\").replace("\t", " ").replace("\n", "\\n")).append('\n');
        }
        Files.writeString(tsv, sb);
    }

    public static List<Chunk> load(Path tsv) throws IOException {
        List<Chunk> out = new ArrayList<>();
        for (String line : Files.readAllLines(tsv)) {
            String[] f = line.split("\t", 5);
            if (f.length < 5) continue;
            StringBuilder t = new StringBuilder();
            String s = f[4];
            for (int i = 0; i < s.length(); i++) {
                char ch = s.charAt(i);
                if (ch == '\\' && i + 1 < s.length()) {
                    char nx = s.charAt(++i);
                    t.append(nx == 'n' ? '\n' : nx);
                } else t.append(ch);
            }
            out.add(new Chunk(Integer.parseInt(f[0]), f[1], f[2], f[3], t.toString()));
        }
        return out;
    }

    /**
     * The areas the map colours chunks by, in legend order: three that a scatter of 9,000 points can keep apart by
     * colour, and the rest (security, tools, client, build...) as "other".
     */
    public static final List<String> AREAS = List.of("language", "core-libs", "hotspot", "other");

    private static final Pattern COMPONENT = Pattern.compile("Component</td><td>([^<]*)");

    /**
     * Each JEP's area ("JEP 454" -> "core-libs"), from the Component row of its page in jeps/; JEPs without a page or
     * a component are "other".
     */
    public static Map<String, String> areas(Path jeps) {
        Map<String, String> out = new HashMap<>();
        if (!Files.isDirectory(jeps)) return out;
        try (Stream<Path> files = Files.list(jeps)) {
            for (Path p : files.filter(f -> f.toString().endsWith(".html")).toList()) {
                String n = p.getFileName().toString().replace(".html", "");
                Matcher m = COMPONENT.matcher(Files.readString(p));
                out.put("JEP " + n, m.find() ? area(m.group(1).replace("&#8201;", "").strip()) : "other");
            }
        } catch (IOException e) {
            // no colours, the map still works
        }
        return out;
    }

    static String area(String component) {
        String top = component.split("/")[0];
        return switch (top) {
            case "specification" -> component.endsWith("language") ? "language" : "hotspot";
            case "hotspot" -> "hotspot";
            case "core-libs" -> "core-libs";
            default -> "other";
        };
    }
}
