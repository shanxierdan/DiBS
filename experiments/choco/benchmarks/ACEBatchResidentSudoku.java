import java.io.BufferedReader;
import java.io.FileReader;
import java.util.Locale;

/** Exploratory ACE worker that reuses one Head across independent instances. */
public final class ACEBatchResidentSudoku {
    public static void main(String[] args) throws Exception {
        if (args.length != 4) throw new IllegalArgumentException(
                "Usage: ACEBatchResidentSudoku INPUT.tsv XCSP_DIR ADVICE.tsv LIMIT");
        int limit = Integer.parseInt(args[3]);
        main.Head head = null;
        long workStart = System.nanoTime();
        int id = 0;
        try (BufferedReader input = new BufferedReader(new FileReader(args[0]));
             BufferedReader advice = new BufferedReader(new FileReader(args[2]))) {
            String line;
            while (id < limit && (line = input.readLine()) != null) {
                String instance = args[1] + "/" + String.format(Locale.ROOT, "%04d.xml", id);
                String[] target = advice.readLine().split("\\t");
                solver.DiBSRootAdvice.reset(Integer.parseInt(target[0]), Integer.parseInt(target[1]));
                dashboard.Input.loadArguments(instance, "-s=1", "-npc");
                if (head == null) head = new main.Head(dashboard.Input.controlFilename);
                else {
                    head.solver = null;
                    head.problem = null;
                }
                head.run();
                if (head.solver == null || head.solver.stats == null)
                    throw new IllegalStateException("ACE failed at " + id);
                solver.Statistics stats = head.solver.stats;
                System.err.printf(Locale.ROOT, "ACE_STATS,%d,%d,%d,%d,%d%n", id,
                        stats.nNodes, stats.nDecisions, stats.nBacktracks, stats.nWrongDecisions);
                System.err.printf(Locale.ROOT, "ACE_DIBS,%d,%d,%d,%d%n", id,
                        solver.DiBSRootAdvice.seen ? 1 : 0,
                        solver.DiBSRootAdvice.used ? 1 : 0,
                        solver.DiBSRootAdvice.actualCell);
                id++;
            }
        }
        System.err.printf(Locale.ROOT, "ACE_WORK,%d,%.3f%n", id,
                (System.nanoTime() - workStart) / 1e6);
    }
}
