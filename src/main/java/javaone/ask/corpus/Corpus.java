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

    /** The JEP text: from the Summary to the end of the main column, without the navigation, sidebar and footer. */
    static String jepBody(String html) {
        int i = html.indexOf(">Summary<");
        String body = i > 0 ? html.substring(i) : html;
        int end = body.indexOf("<div id=\"sidebar\"");
        return end > 0 ? body.substring(0, end) : body;
    }

    static String htmlText(String html) {
        String t = html.replaceAll("(?is)<(script|style|nav|header|footer)[^>]*>.*?</\\1>", " ")
                .replaceAll("(?i)<(br|p|li|h[1-6]|pre|tr)[^>]*>", "\n")
                .replaceAll("<[^>]+>", " ");
        return unescape(t).replaceAll("[ \\t\\x0B\\f\\r]+", " ").replaceAll("\\s*\\n\\s*", "\n").replaceAll("\n{2,}", "\n").strip();
    }

    private static final Pattern NUMERIC_ENTITY = Pattern.compile("&#(x?)([0-9a-fA-F]+);");

    static String unescape(String s) {
        s = NUMERIC_ENTITY.matcher(s).replaceAll(m -> {
            int cp = Integer.parseInt(m.group(2), m.group(1).isEmpty() ? 10 : 16);
            return Matcher.quoteReplacement(cp == 0x2009 || cp == 0x200A ? "" : Character.toString(cp));
        });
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
            // the overlap starts at a sentence or line if there is one in it, else at a word: never mid-word
            int next = Math.max(end - OVERLAP, start + 1);
            int sentence = Math.max(text.indexOf(". ", next), -1);
            int line = text.indexOf('\n', next);
            int at = Math.min(sentence < 0 ? Integer.MAX_VALUE : sentence + 2, line < 0 ? Integer.MAX_VALUE : line + 1);
            if (at >= end) {
                int space = text.indexOf(' ', next);
                at = space >= 0 && space < end ? space + 1 : next;
            }
            start = at;
        }
    }

    /**
     * What is embedded for a chunk: its text with a header naming its project and release under the title. Questions
     * use a project's name ("value classes in Valhalla") that a JEP's own paragraphs rarely repeat (JEP 401 says
     * "Valhalla" twice, the Vector API JEPs that plan to use value classes say it 13 times); with the header every
     * paragraph of JEP 401 is a Valhalla paragraph. The stored text, the page and the prompt are unchanged.
     */
    public static String embeddingText(Chunk c, Jep jep) {
        if (jep == null || (jep.project().isEmpty() && jep.release().isEmpty())) return c.text();
        String header = context(jep);
        int nl = c.text().indexOf('\n');
        return nl < 0 ? c.text() + "\n" + header : c.text().substring(0, nl + 1) + header + "\n" + c.text().substring(nl + 1);
    }

    /** "Project Valhalla · JDK 28", "JDK 22", or "". */
    public static String context(Jep jep) {
        List<String> parts = new ArrayList<>();
        if (!jep.project().isEmpty()) parts.add("Project " + jep.project());
        if (!jep.release().isEmpty()) parts.add("JDK " + jep.release());
        return String.join(" · ", parts);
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

    /**
     * What a JEP page says about itself: its area (for the map's colours), the release that delivered it, and the
     * feature it belongs to. Successive versions of one feature share a {@code family}: "Foreign Function &amp; Memory
     * API (Incubator)" (JDK 17), "(Preview)" (JDK 19) ... and the final "Foreign Function &amp; Memory API" (JDK 22).
     */
    public record Jep(String id, String area, String status, String release, String family, boolean preview, String project) {
        public boolean delivered() {
            return status.endsWith("Delivered");
        }

        /** The release as a number (0 when the JEP has none), for picking the newest version of a feature. */
        public int releaseNumber() {
            return release.matches("\\d+") ? Integer.parseInt(release) : 0;
        }
    }

    private static final Pattern COMPONENT = Pattern.compile("Component</td><td>([^<]*)");
    private static final Pattern STATUS = Pattern.compile("Status</td><td>([^<]*)");
    private static final Pattern DISCUSSION = Pattern.compile("Discussion</td><td>\\s*([a-z0-9]+) dash dev");

    /**
     * The OpenJDK projects a JEP's discussion list can name ("valhalla dash dev at openjdk dot org"); lists of areas
     * (core-libs, hotspot, security...) are not projects.
     */
    static final Map<String, String> PROJECTS = Map.ofEntries(
            Map.entry("amber", "Amber"), Map.entry("babylon", "Babylon"), Map.entry("coin", "Coin"),
            Map.entry("jigsaw", "Jigsaw"), Map.entry("leyden", "Leyden"), Map.entry("lilliput", "Lilliput"),
            Map.entry("loom", "Loom"), Map.entry("nashorn", "Nashorn"), Map.entry("panama", "Panama"),
            Map.entry("valhalla", "Valhalla"), Map.entry("zgc", "ZGC"), Map.entry("shenandoah", "Shenandoah"));
    private static final Pattern RELEASE = Pattern.compile("Release</td><td>([^<]*)");
    private static final Pattern VERSION = Pattern.compile("\\s*\\(([^)]*\\b)?(Preview|Incubator|Experimental)\\)\\s*$");
    private static final Pattern PRODUCTION = Pattern.compile("\\s*\\(Production\\)\\s*$");

    /**
     * Features renamed between rounds, by their old names: from the JEPs' "Relates to" links, kept by hand because
     * those links also join features that are only related (record patterns and pattern matching for switch).
     */
    static final Map<String, String> RENAMED = Map.of(
            "foreign linker api", "foreign function & memory api",
            "foreign-memory access api", "foreign function & memory api",
            "http/2 client", "http client api",
            "unnamed patterns and variables", "unnamed variables & patterns",
            "unnamed classes and instance main methods", "compact source files and instance main methods",
            "implicitly declared classes and instance main methods", "compact source files and instance main methods",
            "simple source files and instance main methods", "compact source files and instance main methods",
            "statements before super(...)", "flexible constructor bodies",
            "stable values", "lazy constants");

    /** Every JEP page in jeps/, by id ("JEP 454"); empty when there are no pages (the app still works). */
    public static Map<String, Jep> jeps(Path jeps) {
        Map<String, Jep> out = new HashMap<>();
        if (!Files.isDirectory(jeps)) return out;
        try (Stream<Path> files = Files.list(jeps)) {
            for (Path p : files.filter(f -> f.getFileName().toString().matches("\\d+\\.html")).toList()) {
                String n = p.getFileName().toString().replace(".html", "");
                String html = Files.readString(p);
                String id = "JEP " + n;
                String name = jepTitle(html, n).replaceFirst("^JEP \\d+:\\s*", "");
                Matcher v = VERSION.matcher(name);
                boolean preview = v.find();
                String family = PRODUCTION.matcher(preview ? name.substring(0, v.start()) : name).replaceFirst("")
                        .strip().toLowerCase(Locale.ROOT);
                family = RENAMED.getOrDefault(family, family);
                Matcher d = DISCUSSION.matcher(html);
                String project = d.find() ? PROJECTS.getOrDefault(d.group(1), "") : "";
                out.put(id, new Jep(id, area(field(COMPONENT, html)), field(STATUS, html), field(RELEASE, html), family, preview, project));
            }
        } catch (IOException e) {
            // no metadata: no colours, no release labels, no newest-version preference
        }
        return out;
    }

    private static String field(Pattern p, String html) {
        Matcher m = p.matcher(html);
        return m.find() ? unescape(m.group(1)).replaceAll("\\s+", " ").strip() : "";
    }

    /**
     * For each JEP that a later, delivered JEP of the same feature supersedes (a preview or incubator round, or an
     * earlier version), that newest delivered JEP: "JEP 424" -> "JEP 454".
     */
    public static Map<String, String> newest(Map<String, Jep> jeps) {
        Map<String, Jep> best = new HashMap<>();
        for (Jep j : jeps.values()) {
            if (!j.delivered() || j.family().isEmpty()) continue;
            best.merge(j.family(), j, (a, b) -> {
                // a final version beats a preview; then the later release
                if (a.preview() != b.preview()) return a.preview() ? b : a;
                return b.releaseNumber() > a.releaseNumber() ? b : a;
            });
        }
        Map<String, String> out = new HashMap<>();
        for (Jep j : jeps.values()) {
            Jep b = best.get(j.family());
            if (b == null || b.id().equals(j.id())) continue;
            boolean later = b.releaseNumber() > j.releaseNumber() || (j.preview() && !b.preview());
            if (later) out.put(j.id(), b.id());
        }
        return out;
    }

    static String area(String component) {
        component = component.replace(" ", "");
        String top = component.split("/")[0];
        return switch (top) {
            case "specification" -> component.endsWith("language") ? "language" : "hotspot";
            case "hotspot" -> "hotspot";
            case "core-libs" -> "core-libs";
            default -> "other";
        };
    }
}
