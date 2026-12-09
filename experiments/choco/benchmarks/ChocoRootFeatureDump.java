import java.io.*;
import java.nio.charset.StandardCharsets;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.Solver;
import org.chocosolver.solver.variables.IntVar;

/** Emit exact Choco AC root states for all-cell DiBS completion advice. */
public final class ChocoRootFeatureDump {
    public static void main(String[] args) throws Exception {
        if (args.length != 1) throw new IllegalArgumentException("Usage: ChocoRootFeatureDump INPUT.tsv");
        try (BufferedReader input = new BufferedReader(new FileReader(args[0]));
             DataOutputStream out = new DataOutputStream(new BufferedOutputStream(System.out, 65536))) {
            String line;
            while ((line = input.readLine()) != null) {
                String puzzle = line.substring(0, 81);
                Model model = new Model("Sudoku AC root dump");
                IntVar[] x = new IntVar[81];
                for (int i = 0; i < 81; i++) {
                    int clue = puzzle.charAt(i) - '0';
                    x[i] = clue == 0 ? model.intVar("x" + i, 1, 9)
                                      : model.intVar("x" + i, clue);
                }
                for (int u = 0; u < 9; u++) {
                    IntVar[] row = new IntVar[9], col = new IntVar[9], box = new IntVar[9];
                    for (int j = 0; j < 9; j++) {
                        row[j] = x[u * 9 + j];
                        col[j] = x[j * 9 + u];
                        box[j] = x[(3 * (u / 3) + j / 3) * 9 + 3 * (u % 3) + j % 3];
                    }
                    model.allDifferent(row, "AC").post();
                    model.allDifferent(col, "AC").post();
                    model.allDifferent(box, "AC").post();
                }
                Solver solver = model.getSolver();
                solver.propagate();
                out.writeInt(1);
                out.write(puzzle.getBytes(StandardCharsets.US_ASCII));
                for (IntVar v : x) out.writeByte(v.isInstantiated() ? '0' + v.getValue() : '0');
                for (IntVar v : x) {
                    int mask = 0;
                    for (int d = 1; d <= 9; d++) if (v.contains(d)) mask |= 1 << d;
                    out.writeShort(mask);
                }
                out.writeByte(0);
            }
            out.writeInt(0);
            out.flush();
        }
    }
}
