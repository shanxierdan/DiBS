import java.io.BufferedReader;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.BufferedWriter;
import java.util.Locale;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.SettingsBuilder;
import org.chocosolver.solver.Solver;
import org.chocosolver.solver.search.strategy.Search;
import org.chocosolver.solver.search.strategy.selectors.variables.DomOverWDeg;
import org.chocosolver.solver.variables.IntVar;

/** Choco 6 lazy-clause-generation variant of the 27-all-different model. */
public final class ChocoLCGSudoku {
    public static void main(String[] args) throws Exception {
        if (args.length != 2) throw new IllegalArgumentException("Usage: ChocoLCGSudoku INPUT.tsv OUTPUT.csv");
        long workStart = System.nanoTime();
        long solveNs = 0, nodes = 0;
        int count = 0;
        try (BufferedReader input = new BufferedReader(new FileReader(args[0]));
             BufferedWriter output = new BufferedWriter(new FileWriter(args[1]))) {
            output.write("id,valid,time_ms,nodes,decisions,backtracks\n");
            String line;
            while ((line = input.readLine()) != null) {
                String[] fields = line.split("\\t");
                String puzzle = fields[0], expected = fields[1];
                long started = System.nanoTime();
                Model model = new Model("Sudoku LCG", SettingsBuilder.init().setLCG(true).build());
                IntVar[] x = new IntVar[81];
                for (int i = 0; i < 81; i++) {
                    int clue = puzzle.charAt(i) - '0';
                    x[i] = clue == 0 ? model.intVar("x" + i, 1, 9)
                                       : model.intVar("x" + i, clue);
                }
                for (int unit = 0; unit < 9; unit++) {
                    IntVar[] row = new IntVar[9], col = new IntVar[9], box = new IntVar[9];
                    for (int j = 0; j < 9; j++) {
                        row[j] = x[unit * 9 + j];
                        col[j] = x[j * 9 + unit];
                        box[j] = x[(3 * (unit / 3) + j / 3) * 9 + 3 * (unit % 3) + j % 3];
                    }
                    model.allDifferent(row, "AC").post();
                    model.allDifferent(col, "AC").post();
                    model.allDifferent(box, "AC").post();
                }
                Solver solver = model.getSolver();
                solver.setSearch(Search.intVarSearch(new DomOverWDeg<>(x, 0L),
                                                    IntVar::getLB, x));
                if (!solver.solve()) throw new IllegalStateException("No solution at " + count);
                StringBuilder actual = new StringBuilder(81);
                for (IntVar var : x) actual.append(var.getValue());
                if (!actual.toString().equals(expected))
                    throw new IllegalStateException("Wrong solution at " + count);
                long elapsed = System.nanoTime() - started;
                solveNs += elapsed;
                nodes += solver.getNodeCount();
                output.write(String.format(Locale.ROOT, "%d,1,%.6f,%d,%d,%d%n",
                        count, elapsed / 1e6, solver.getNodeCount(),
                        solver.getDecisionCount(), solver.getBackTrackCount()));
                count++;
            }
        }
        System.out.printf(Locale.ROOT,
                "{\"puzzles\":%d,\"work_ms\":%.3f,\"solve_sum_ms\":%.3f,\"nodes\":%d}%n",
                count, (System.nanoTime() - workStart) / 1e6, solveNs / 1e6, nodes);
    }
}
