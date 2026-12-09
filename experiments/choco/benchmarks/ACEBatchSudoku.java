import java.io.BufferedReader;
import java.io.FileReader;
import java.lang.reflect.Field;
import java.util.Locale;

/** Reuse one JVM for ACE's independent XCSP3 instances. Parse output in Python. */
public final class ACEBatchSudoku {
    public static void main(String[] args) throws Exception {
        if (args.length != 2) throw new IllegalArgumentException("Usage: ACEBatchSudoku INPUT.tsv XCSP3_DIR");
        long workStart = System.nanoTime();
        Field headsField = main.Head.class.getDeclaredField("heads");
        headsField.setAccessible(true);
        int count = 0;
        try (BufferedReader input = new BufferedReader(new FileReader(args[0]))) {
            String line;
            while ((line = input.readLine()) != null) {
                String[] fields = line.split("\\t");
                if (fields.length != 2) throw new IllegalArgumentException("Expected puzzle and solution TSV");
                String instance = args[1] + "/" + String.format(Locale.ROOT, "%04d.xml", count);
                long started = System.nanoTime();
                main.Head.main(new String[]{instance, "-s=1", "-npc"});
                main.Head[] heads = (main.Head[]) headsField.get(null);
                if (heads.length != 1) throw new IllegalStateException("Expected one ACE worker");
                heads[0].join();
                solver.Statistics stats = heads[0].solver.stats;
                if (stats == null) throw new IllegalStateException("Missing ACE statistics");
                System.err.printf(Locale.ROOT, "ACE_STATS,%d,%d,%d,%d,%d%n",
                        count, stats.nNodes, stats.nDecisions,
                        stats.nBacktracks, stats.nWrongDecisions);
                System.err.printf(Locale.ROOT, "ACE_CALL,%d,%.3f%n",
                        count, (System.nanoTime() - started) / 1e6);
                count++;
            }
        }
        System.err.printf(Locale.ROOT, "ACE_WORK,%d,%.3f%n",
                count, (System.nanoTime() - workStart) / 1e6);
    }
}
