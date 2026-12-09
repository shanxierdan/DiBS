import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.FileReader;
import java.io.FileWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Locale;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.SettingsBuilder;
import org.chocosolver.solver.Solver;
import org.chocosolver.solver.search.strategy.Search;
import org.chocosolver.solver.search.strategy.selectors.variables.DomOverWDeg;
import org.chocosolver.solver.variables.IntVar;

/** Keep each Choco model alive across a batched root-policy GPU request. */
public final class ChocoBatchRoot {
    private static final class Gate {
        final double threshold, intercept;
        final double[] mean, scale, coefficient;

        Gate(String path) throws Exception {
            java.util.List<String> lines = Files.readAllLines(Path.of(path));
            threshold = Double.parseDouble(lines.get(0));
            intercept = Double.parseDouble(lines.get(1));
            mean = parse(lines.get(2));
            scale = parse(lines.get(3));
            coefficient = parse(lines.get(4));
            if (mean.length != 15 || scale.length != 15 || coefficient.length != 15)
                throw new IllegalArgumentException("Gate requires 15 features");
        }

        private static double[] parse(String line) {
            String[] values = line.split(",");
            double[] output = new double[values.length];
            for (int i = 0; i < values.length; i++) output[i] = Double.parseDouble(values[i]);
            return output;
        }

        boolean query(Context ctx) {
            int[] size = new int[81];
            int clues = 0, fixed = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, sum = 0, sumSq = 0;
            for (int i = 0; i < 81; i++) {
                if (ctx.puzzle.charAt(i) != '0') clues++;
                if (ctx.state.charAt(i) != '0') fixed++;
                size[i] = Integer.bitCount(ctx.domains[i]);
                if (size[i] == 2) d2++;
                if (size[i] == 3) d3++;
                if (size[i] == 4) d4++;
                if (size[i] >= 5) d5++;
                sum += size[i];
                sumSq += size[i] * size[i];
            }
            int cell = ctx.cell;
            if (cell < 0) return false;
            int r = cell / 9, c = cell % 9;
            int peerFree = 0, rowFree = 0, colFree = 0, boxFree = 0;
            int supportMin = Integer.MAX_VALUE, supportMax = 0;
            boolean[] peer = new boolean[81];
            for (int i = 0; i < 81; i++) {
                int ir = i / 9, ic = i % 9;
                boolean inRow = ir == r, inCol = ic == c;
                boolean inBox = ir / 3 == r / 3 && ic / 3 == c / 3;
                if (size[i] > 1) {
                    if (inRow) rowFree++;
                    if (inCol) colFree++;
                    if (inBox) boxFree++;
                }
                if (i != cell && (inRow || inCol || inBox)) {
                    peer[i] = true;
                    if (size[i] > 1) peerFree++;
                }
            }
            for (int digit = 1; digit <= 9; digit++) {
                if ((ctx.domains[cell] & (1 << digit)) == 0) continue;
                int support = 0;
                for (int i = 0; i < 81; i++)
                    if (peer[i] && (ctx.domains[i] & (1 << digit)) != 0) support++;
                supportMin = Math.min(supportMin, support);
                supportMax = Math.max(supportMax, support);
            }
            double[] f = {clues, fixed, d2, d3, d4, d5, sum, sumSq, size[cell],
                          peerFree, rowFree, colFree, boxFree, supportMin, supportMax};
            double logit = intercept;
            for (int i = 0; i < f.length; i++)
                logit += coefficient[i] * (f[i] - mean[i]) / scale[i];
            return logit >= Math.log(threshold / (1.0 - threshold));
        }
    }

    /** Screen by clues and elementary candidate counts before Choco propagation. */
    private static final class PreGate {
        final double threshold, intercept;
        final double[] mean, scale, coefficient;

        PreGate(String path) throws Exception {
            java.util.List<String> lines = Files.readAllLines(Path.of(path));
            threshold = Double.parseDouble(lines.get(0));
            intercept = Double.parseDouble(lines.get(1));
            mean = Gate.parse(lines.get(2));
            scale = Gate.parse(lines.get(3));
            coefficient = Gate.parse(lines.get(4));
            if (mean.length != 16 || scale.length != 16 || coefficient.length != 16)
                throw new IllegalArgumentException("Pre-gate requires 16 features");
        }

        boolean query(String puzzle) {
            int[] counts = new int[27], occupied = new int[27];
            int clues = 0;
            for (int i = 0; i < 81; i++) {
                int digit = puzzle.charAt(i) - '0';
                if (digit == 0) continue;
                clues++;
                int r = i / 9, c = i % 9, b = 3 * (r / 3) + c / 3;
                counts[r]++; counts[9 + c]++; counts[18 + b]++;
                occupied[r] |= 1 << digit;
                occupied[9 + c] |= 1 << digit;
                occupied[18 + b] |= 1 << digit;
            }
            double[] f = new double[16];
            f[0] = clues;
            for (int section = 0; section < 3; section++) {
                int min = 9, max = 0, sumSq = 0;
                for (int i = 9 * section; i < 9 * section + 9; i++) {
                    min = Math.min(min, counts[i]);
                    max = Math.max(max, counts[i]);
                    sumSq += counts[i] * counts[i];
                }
                int offset = 1 + 3 * section;
                f[offset] = min; f[offset + 1] = max; f[offset + 2] = sumSq;
            }
            for (int i = 0; i < 81; i++) {
                if (puzzle.charAt(i) != '0') continue;
                int r = i / 9, c = i % 9, b = 3 * (r / 3) + c / 3;
                int size = 9 - Integer.bitCount(
                        occupied[r] | occupied[9 + c] | occupied[18 + b]);
                f[10] += size;
                f[11] += size * size;
                if (size >= 1 && size <= 3) f[11 + size]++;
                else if (size >= 4) f[15]++;
            }
            double logit = intercept;
            for (int i = 0; i < f.length; i++)
                logit += coefficient[i] * (f[i] - mean[i]) / scale[i];
            return logit >= Math.log(threshold / (1.0 - threshold));
        }
    }

    private static final class Context {
        final int id;
        final String puzzle, solution;
        final Model model = Boolean.getBoolean("dibs.lcg")
                ? new Model("Sudoku LCG batched root", SettingsBuilder.init().setLCG(true).build())
                : new Model("Sudoku batched root");
        final IntVar[] cells = new IntVar[81];
        final Solver solver;
        final int cell;
        final int[] domains = new int[81];
        final String state;
        final double buildMs;
        final boolean capture;
        final long admittedNs;

        Context(int id, String puzzle, String solution, boolean capture, long admittedNs) throws Exception {
            long started = System.nanoTime();
            this.id = id;
            this.puzzle = puzzle;
            this.solution = solution;
            this.capture = capture;
            this.admittedNs = admittedNs;
            for (int i = 0; i < 81; i++) {
                int clue = puzzle.charAt(i) - '0';
                cells[i] = clue == 0 ? model.intVar("x" + i, 1, 9)
                                      : model.intVar("x" + i, clue);
            }
            for (int unit = 0; unit < 9; unit++) {
                IntVar[] row = new IntVar[9], col = new IntVar[9], box = new IntVar[9];
                for (int j = 0; j < 9; j++) {
                    row[j] = cells[unit * 9 + j];
                    col[j] = cells[j * 9 + unit];
                    box[j] = cells[(3 * (unit / 3) + j / 3) * 9 + 3 * (unit % 3) + j % 3];
                }
                model.allDifferent(row, "AC").post();
                model.allDifferent(col, "AC").post();
                model.allDifferent(box, "AC").post();
            }
            solver = model.getSolver();
            if (capture) {
                solver.propagate();
                StringBuilder snapshot = new StringBuilder(81);
                for (int i = 0; i < 81; i++) {
                    snapshot.append(cells[i].isInstantiated() ? cells[i].getValue() : 0);
                    int mask = 0;
                    for (int digit = 1; digit <= 9; digit++)
                        if (cells[i].contains(digit)) mask |= 1 << digit;
                    domains[i] = mask;
                }
                state = snapshot.toString();
                // getVariable may reorder its input array, so use a copy.
                IntVar[] selectionCells = cells.clone();
                IntVar selected = new DomOverWDeg<>(selectionCells, 0L).getVariable(selectionCells);
                cell = selected == null ? -1 : Integer.parseInt(selected.getName().substring(1));
            } else {
                state = null;
                cell = -1;
            }
            buildMs = (System.nanoTime() - started) / 1e6;
        }

        void writeFeatures(DataOutputStream out) throws Exception {
            out.write(puzzle.getBytes(StandardCharsets.US_ASCII));
            out.write(state.getBytes(StandardCharsets.US_ASCII));
            for (int mask : domains) out.writeShort(mask);
            out.writeByte(cell);
        }

        String solve(int[] order, int[] cachedValues, boolean queried) {
            long started = System.nanoTime();
            final boolean[] first = {true};
            if (cell >= 0) {
                int chosen = order[0];
                if ((domains[cell] & (1 << chosen)) == 0)
                    throw new IllegalArgumentException("Illegal model value at " + id);
                solver.setSearch(Search.intVarSearch(new DomOverWDeg<>(cells, 0L), var -> {
                    if (first[0]) {
                        first[0] = false;
                        int actual = Integer.parseInt(var.getName().substring(1));
                        if (actual != cell || !var.contains(chosen))
                            throw new IllegalStateException("Root selection changed at " + id);
                        return chosen;
                    }
                    if (order.length > 1 && var == cells[cell])
                        for (int value : order)
                            if (value > 0 && var.contains(value)) return value;
                    if (cachedValues != null) {
                        int index = Integer.parseInt(var.getName().substring(1));
                        for (int j = 0; j < 9; j++) {
                            int value = cachedValues[9 * index + j];
                            if (var.contains(value)) return value;
                        }
                    }
                    return var.getLB();
                }, cells));
            } else {
                solver.setSearch(Search.domOverWDegSearch(cells));
            }
            boolean solved = solver.solve();
            StringBuilder actual = new StringBuilder(81);
            if (solved) for (IntVar var : cells) actual.append(var.getValue());
            if (!solved || (solution != null && !actual.toString().equals(solution)))
                throw new IllegalStateException("Wrong solution at " + id);
            double solveMs = (System.nanoTime() - started) / 1e6;
            double timeMs = (System.nanoTime() - admittedNs) / 1e6;
            return String.format(Locale.ROOT, "%d,%d,%d,%.6f,%.6f,%d,%d,%d,%d,%d,%.6f,%s%n",
                    id, 1, solver.getNodeCount(), buildMs, solveMs, cell,
                    order[0], queried ? 1 : 0, solver.getDecisionCount(),
                    solver.getBackTrackCount(), timeMs, actual);
        }
    }

    private static final class NativeRecord {
        final int id;
        final String puzzle, solution;
        final long admittedNs;

        NativeRecord(int id, String puzzle, String solution, long admittedNs) {
            this.id = id;
            this.puzzle = puzzle;
            this.solution = solution;
            this.admittedNs = admittedNs;
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 3 || args.length > 5)
            throw new IllegalArgumentException("Usage: ChocoBatchRoot INPUT.tsv RESULTS.csv BATCH_SIZE [GATE.weights|pre:WEIGHTS] [rank|cache]");
        int batchSize = Integer.parseInt(args[2]);
        if (batchSize < 1) throw new IllegalArgumentException("Positive batch size required");
        boolean rank = args.length > 3 && args[args.length - 1].equals("rank");
        boolean cache = args.length > 3 && args[args.length - 1].equals("cache");
        boolean hasGate = args.length > 3 + ((rank || cache) ? 1 : 0);
        PreGate preGate = hasGate && args[3].startsWith("pre:")
                ? new PreGate(args[3].substring(4)) : null;
        Gate gate = hasGate && preGate == null ? new Gate(args[3]) : null;
        if (args.length == 5 && !rank && !cache)
            throw new IllegalArgumentException("Fifth argument must be rank or cache");
        long gateNs = 0, encodeNs = 0, nativeNs = 0, replyNs = 0, guidedNs = 0;
        try (BufferedReader input = new BufferedReader(new FileReader(args[0]));
             BufferedWriter result = new BufferedWriter(new FileWriter(args[1]));
             DataOutputStream out = new DataOutputStream(new BufferedOutputStream(System.out, 65536));
             DataInputStream in = new DataInputStream(new BufferedInputStream(System.in, 65536))) {
            result.write("id,valid,nodes,build_ms,solve_ms,cell,chosen,queried,decisions,backtracks,time_ms,solution\n");
            long workStart = System.nanoTime();
            int id = 0;
            boolean done = false;
            while (!done) {
                ArrayList<Context> batch = new ArrayList<>(batchSize);
                ArrayList<NativeRecord> deferredNative = new ArrayList<>(batchSize);
                for (int j = 0; j < batchSize; j++) {
                    String line = input.readLine();
                    if (line == null) { done = true; break; }
                    long admittedNs = System.nanoTime();
                    String[] fields = line.split("\\t", -1);
                    if (fields.length > 2 || !fields[0].matches("[0-9]{81}")
                            || (fields.length == 2 && !fields[1].matches("[1-9]{81}"))) {
                        throw new IllegalArgumentException("Expected an 81-digit puzzle and optional TSV solution");
                    }
                    String expected = fields.length == 2 ? fields[1] : null;
                    long gateStart = System.nanoTime();
                    boolean capture = preGate == null || preGate.query(fields[0]);
                    gateNs += System.nanoTime() - gateStart;
                    if (capture) batch.add(new Context(id++, fields[0], expected, true, admittedNs));
                    else deferredNative.add(new NativeRecord(id++, fields[0], expected, admittedNs));
                }
                if (batch.isEmpty() && deferredNative.isEmpty()) break;
                ArrayList<Context> query = new ArrayList<>(batch.size());
                ArrayList<Context> nativeOnly = new ArrayList<>(batch.size());
                long phaseStart = System.nanoTime();
                for (Context ctx : batch) {
                    if (ctx.cell >= 0 && (gate == null || gate.query(ctx))) query.add(ctx);
                    else nativeOnly.add(ctx);
                }
                gateNs += System.nanoTime() - phaseStart;
                if (!query.isEmpty()) {
                    phaseStart = System.nanoTime();
                    out.writeInt(query.size());
                    for (Context ctx : query) ctx.writeFeatures(out);
                    out.flush();
                    encodeNs += System.nanoTime() - phaseStart;
                }
                // CPU solves the skipped puzzles while the GPU scores the query batch.
                phaseStart = System.nanoTime();
                for (NativeRecord row : deferredNative)
                    result.write(new Context(row.id, row.puzzle, row.solution, false,
                            row.admittedNs).solve(new int[]{0}, null, false));
                for (Context ctx : nativeOnly)
                    result.write(ctx.solve(new int[]{ctx.cell < 0 ? 0
                            : Integer.numberOfTrailingZeros(ctx.domains[ctx.cell])}, null, false));
                nativeNs += System.nanoTime() - phaseStart;
                for (Context ctx : query) {
                    phaseStart = System.nanoTime();
                    int[] order = new int[rank ? 9 : 1];
                    for (int i = 0; i < order.length; i++) order[i] = in.readUnsignedByte();
                    int[] cachedValues = null;
                    if (cache) {
                        cachedValues = new int[729];
                        for (int i = 0; i < cachedValues.length; i++)
                            cachedValues[i] = in.readUnsignedByte();
                    }
                    replyNs += System.nanoTime() - phaseStart;
                    phaseStart = System.nanoTime();
                    result.write(ctx.solve(order, cachedValues, true));
                    guidedNs += System.nanoTime() - phaseStart;
                }
                result.flush();
            }
            out.writeInt(0);
            out.flush();
            System.err.printf(Locale.ROOT, "WORK_MS,%.3f%n",
                    (System.nanoTime() - workStart) / 1e6);
            System.err.printf(Locale.ROOT,
                    "PHASE_MS,gate=%.3f,encode=%.3f,native=%.3f,reply=%.3f,guided=%.3f%n",
                    gateNs / 1e6, encodeNs / 1e6, nativeNs / 1e6,
                    replyNs / 1e6, guidedNs / 1e6);
        }
    }
}
