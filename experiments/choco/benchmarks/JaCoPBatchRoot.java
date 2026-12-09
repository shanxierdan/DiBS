import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import org.jacop.constraints.Alldifferent;
import org.jacop.core.IntVar;
import org.jacop.core.Store;
import org.jacop.search.*;

/** Resident JaCoP worker. The only guided action is the first value choice. */
public final class JaCoPBatchRoot {
    private static final class Item {
        final int id;
        final String puzzle, expected;
        final Store store = new Store();
        final IntVar[] x = new IntVar[81];
        final int cell;
        final double buildMs;

        Item(int id, String puzzle, String expected) {
            long start = System.nanoTime();
            this.id = id;
            this.puzzle = puzzle;
            this.expected = expected;
            for (int i = 0; i < 81; i++) {
                int clue = puzzle.charAt(i) - '0';
                x[i] = new IntVar(store, "x" + i, clue == 0 ? 1 : clue,
                                  clue == 0 ? 9 : clue);
            }
            for (int u = 0; u < 9; u++) {
                IntVar[] row = new IntVar[9], col = new IntVar[9], box = new IntVar[9];
                for (int j = 0; j < 9; j++) {
                    row[j] = x[u * 9 + j];
                    col[j] = x[j * 9 + u];
                    box[j] = x[(3 * (u / 3) + j / 3) * 9 + 3 * (u % 3) + j % 3];
                }
                store.impose(new Alldifferent(row));
                store.impose(new Alldifferent(col));
                store.impose(new Alldifferent(box));
            }
            if (!store.consistency()) throw new IllegalArgumentException("Invalid puzzle " + id);
            int best = -1, size = 10;
            for (int i = 0; i < 81; i++)
                if (x[i].getSize() > 1 && x[i].getSize() < size) {
                    best = i;
                    size = x[i].getSize();
                }
            cell = best;
            buildMs = (System.nanoTime() - start) / 1e6;
        }

        void features(DataOutputStream out) throws IOException {
            out.write(puzzle.getBytes(StandardCharsets.US_ASCII));
            for (IntVar var : x) out.writeByte(var.getSize() == 1 ? '0' + var.value() : '0');
            for (IntVar var : x) {
                int mask = 0;
                for (int d = 1; d <= 9; d++) if (var.dom().contains(d)) mask |= 1 << d;
                out.writeShort(mask);
            }
            out.writeByte(cell);
        }

        String solve(int preferred, boolean guide, long workStart) {
            long start = System.nanoTime();
            DepthFirstSearch<IntVar> search = new DepthFirstSearch<>();
            search.setPrintInfo(false);
            final boolean[] first = {true};
            final int[] actualRoot = {-1};
            Indomain<IntVar> choose = var -> {
                if (first[0]) {
                    first[0] = false;
                    for (int i = 0; i < 81; i++) if (x[i] == var) { actualRoot[0] = i; break; }
                    if (guide && actualRoot[0] == cell && var.dom().contains(preferred))
                        return preferred;
                }
                return var.min();
            };
            boolean solved = search.labeling(store,
                    new SimpleSelect<>(x, new SmallestDomain<>(), choose));
            if (!solved) throw new IllegalStateException("Unsolved " + id);
            StringBuilder actual = new StringBuilder(81);
            for (IntVar var : x) actual.append(var.value());
            if (!actual.toString().equals(expected))
                throw new IllegalStateException("Wrong solution " + id);
            return String.format(Locale.ROOT, "%d,1,%d,%d,%d,%.6f,%.6f,%d,%d,%d,%.6f%n",
                    id, search.getNodes(), search.getDecisions(), search.getBacktracks(),
                    buildMs, (System.nanoTime() - start) / 1e6, cell, preferred,
                    cell < 0 || actualRoot[0] == cell ? 1 : 0,
                    (System.nanoTime() - workStart) / 1e6);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 4 || (!args[3].equals("native") && !args[3].equals("root")))
            throw new IllegalArgumentException("Usage: JaCoPBatchRoot input.tsv output.csv batch-size native|root");
        int batchSize = Integer.parseInt(args[2]);
        boolean guide = args[3].equals("root");
        try (BufferedReader input = new BufferedReader(new FileReader(args[0]));
             BufferedWriter output = new BufferedWriter(new FileWriter(args[1]));
             DataOutputStream out = new DataOutputStream(new BufferedOutputStream(System.out));
             DataInputStream in = new DataInputStream(new BufferedInputStream(System.in))) {
            output.write("id,valid,nodes,decisions,backtracks,build_ms,solve_ms,cell,value,root_match,time_ms\n");
            long workStart = System.nanoTime();
            int id = 0;
            while (true) {
                ArrayList<Item> batch = new ArrayList<>(batchSize);
                for (int j = 0; j < batchSize; j++) {
                    String line = input.readLine();
                    if (line == null) break;
                    String[] fields = line.split("\\t");
                    if (fields.length != 2 || fields[0].length() != 81 || fields[1].length() != 81)
                        throw new IllegalArgumentException("Bad input row " + id);
                    batch.add(new Item(id++, fields[0], fields[1]));
                }
                if (batch.isEmpty()) break;
                if (guide) {
                    out.writeInt(batch.size());
                    for (Item item : batch) item.features(out);
                    out.flush();
                }
                for (Item item : batch) {
                    int preferred = guide ? in.readUnsignedByte() : 0;
                    output.write(item.solve(preferred, guide, workStart));
                }
                output.flush();
            }
            out.writeInt(0);
            out.flush();
            System.err.printf(Locale.ROOT, "WORK_MS,%d,%.3f%n",
                    id, (System.nanoTime() - workStart) / 1e6);
        }
    }
}
