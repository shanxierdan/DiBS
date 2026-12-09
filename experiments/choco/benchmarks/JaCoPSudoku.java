import java.io.BufferedReader;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.BufferedWriter;
import java.util.Locale;
import org.jacop.constraints.Alldifferent;
import org.jacop.core.IntVar;
import org.jacop.core.Store;
import org.jacop.search.DepthFirstSearch;
import org.jacop.search.IndomainMin;
import org.jacop.search.SimpleSelect;
import org.jacop.search.SmallestDomain;

/** 27 all-different Sudoku model, one JaCoP Store per puzzle. */
public final class JaCoPSudoku {
    public static void main(String[] args) throws Exception {
        if (args.length != 2) throw new IllegalArgumentException("Usage: JaCoPSudoku INPUT.tsv OUTPUT.csv");
        long workStart = System.nanoTime();
        long solveNs = 0;
        int count = 0;
        try (BufferedReader input = new BufferedReader(new FileReader(args[0]));
             BufferedWriter output = new BufferedWriter(new FileWriter(args[1]))) {
            output.write("id,valid,time_ms,nodes,decisions,backtracks\n");
            String line;
            while ((line = input.readLine()) != null) {
                String[] fields = line.split("\\t");
                if (fields.length != 2) throw new IllegalArgumentException("Expected puzzle and solution TSV");
                String puzzle = fields[0], expected = fields[1];
                long solveStart = System.nanoTime();
                Store store = new Store();
                IntVar[] x = new IntVar[81];
                for (int i = 0; i < 81; i++) {
                    int clue = puzzle.charAt(i) - '0';
                    x[i] = new IntVar(store, "x" + i, clue == 0 ? 1 : clue,
                                     clue == 0 ? 9 : clue);
                }
                for (int unit = 0; unit < 9; unit++) {
                    IntVar[] row = new IntVar[9], col = new IntVar[9], box = new IntVar[9];
                    for (int j = 0; j < 9; j++) {
                        row[j] = x[unit * 9 + j];
                        col[j] = x[j * 9 + unit];
                        box[j] = x[(3 * (unit / 3) + j / 3) * 9 + 3 * (unit % 3) + j % 3];
                    }
                    store.impose(new Alldifferent(row));
                    store.impose(new Alldifferent(col));
                    store.impose(new Alldifferent(box));
                }
                DepthFirstSearch<IntVar> search = new DepthFirstSearch<>();
                search.setPrintInfo(false);
                boolean solved = search.labeling(store,
                        new SimpleSelect<>(x, new SmallestDomain<>(), new IndomainMin<>()));
                if (!solved) throw new IllegalStateException("Unsolved puzzle " + count);
                StringBuilder actual = new StringBuilder(81);
                for (IntVar var : x) actual.append(var.value());
                if (!actual.toString().equals(expected))
                    throw new IllegalStateException("Wrong solution at " + count + ": " + actual);
                long elapsed = System.nanoTime() - solveStart;
                solveNs += elapsed;
                output.write(String.format(Locale.ROOT, "%d,1,%.6f,%d,%d,%d%n",
                        count, elapsed / 1e6, search.getNodes(),
                        search.getDecisions(), search.getBacktracks()));
                count++;
            }
        }
        System.out.printf(Locale.ROOT, "{\"puzzles\":%d,\"work_ms\":%.3f,\"solve_sum_ms\":%.3f}%n",
                count, (System.nanoTime() - workStart) / 1e6, solveNs / 1e6);
    }
}
