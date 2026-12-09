import java.io.BufferedReader;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.FileReader;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.Solver;
import org.chocosolver.solver.search.strategy.Search;
import org.chocosolver.solver.search.strategy.selectors.variables.DomOverWDeg;
import org.chocosolver.solver.search.strategy.selectors.values.IntValueSelector;
import org.chocosolver.solver.variables.IntVar;
import org.chocosolver.solver.exception.ContradictionException;

/** One Choco model for every strategy; the prior is queried once before search. */
public final class ChocoSudoku {
    private static final int[] FULL_HOUSE = new int[27 * 9];
    private static final int[][] PEERS = new int[81][];
    static {
        for (int house = 0; house < 9; house++) {
            for (int j = 0; j < 9; j++) {
                FULL_HOUSE[house * 9 + j] = house * 9 + j;
                FULL_HOUSE[(9 + house) * 9 + j] = j * 9 + house;
                FULL_HOUSE[(18 + house) * 9 + j] =
                        (3 * (house / 3) + j / 3) * 9 + 3 * (house % 3) + j % 3;
            }
        }
        for (int cell = 0; cell < 81; cell++) {
            boolean[] included = new boolean[81];
            for (int house = 0; house < 27; house++) {
                boolean contains = false;
                for (int j = 0; j < 9; j++)
                    if (FULL_HOUSE[house * 9 + j] == cell) contains = true;
                if (contains)
                    for (int j = 0; j < 9; j++) included[FULL_HOUSE[house * 9 + j]] = true;
            }
            included[cell] = false;
            int count = 0;
            for (boolean flag : included) if (flag) count++;
            PEERS[cell] = new int[count];
            int cursor = 0;
            for (int other = 0; other < 81; other++)
                if (included[other]) PEERS[cell][cursor++] = other;
        }
    }

    private static double impactScore(int cell, int digit, IntVar[] cells,
                                      double[] scores, double weight) {
        double result = scores[cell * 9 + digit - 1];
        for (int peer : PEERS[cell]) {
            IntVar variable = cells[peer];
            if (variable.isInstantiated() || !variable.contains(digit)) continue;
            double max = Double.NEGATIVE_INFINITY;
            for (int value = variable.getLB(); value <= 9; value = variable.nextValue(value)) {
                if (value > 9) break;
                max = Math.max(max, scores[peer * 9 + value - 1]);
            }
            double denominator = 0;
            for (int value = variable.getLB(); value <= 9; value = variable.nextValue(value)) {
                if (value > 9) break;
                denominator += Math.exp(scores[peer * 9 + value - 1] - max);
            }
            double probability = Math.exp(scores[peer * 9 + digit - 1] - max) / denominator;
            result += weight * Math.log1p(-Math.min(probability, 1 - 1e-12));
        }
        return result;
    }

    /** Max-marginal support of each assignment in each all-different house. */
    private static double[] projectScores(double[] scores, IntVar[] cells) {
        double[] projected = scores.clone();
        for (int house = 0; house < 27; house++) {
            double[][] weight = new double[9][9];
            for (int i = 0; i < 9; i++) {
                int cell = FULL_HOUSE[house * 9 + i];
                for (int d = 0; d < 9; d++) {
                    weight[i][d] = cells[cell].contains(d + 1)
                            ? scores[cell * 9 + d] : Double.NEGATIVE_INFINITY;
                }
            }
            double[][] forward = new double[10][512];
            double[][] backward = new double[10][512];
            for (int i = 0; i <= 9; i++) {
                java.util.Arrays.fill(forward[i], Double.NEGATIVE_INFINITY);
                java.util.Arrays.fill(backward[i], Double.NEGATIVE_INFINITY);
            }
            forward[0][0] = 0;
            backward[9][0] = 0;
            for (int i = 0; i < 9; i++) {
                for (int mask = 0; mask < 512; mask++) {
                    double base = forward[i][mask];
                    if (!Double.isFinite(base)) continue;
                    for (int d = 0; d < 9; d++) {
                        int bit = 1 << d;
                        if ((mask & bit) == 0 && Double.isFinite(weight[i][d])) {
                            int next = mask | bit;
                            forward[i + 1][next] = Math.max(forward[i + 1][next], base + weight[i][d]);
                        }
                    }
                }
            }
            for (int i = 8; i >= 0; i--) {
                for (int mask = 0; mask < 512; mask++) {
                    double base = backward[i + 1][mask];
                    if (!Double.isFinite(base)) continue;
                    for (int d = 0; d < 9; d++) {
                        int bit = 1 << d;
                        if ((mask & bit) == 0 && Double.isFinite(weight[i][d])) {
                            int next = mask | bit;
                            backward[i][next] = Math.max(backward[i][next], base + weight[i][d]);
                        }
                    }
                }
            }
            double optimum = forward[9][511];
            if (!Double.isFinite(optimum)) continue;
            for (int i = 0; i < 9; i++) {
                int cell = FULL_HOUSE[house * 9 + i];
                if (cells[cell].isInstantiated()) continue;
                for (int d = 0; d < 9; d++) {
                    if (!Double.isFinite(weight[i][d])) continue;
                    double forced = Double.NEGATIVE_INFINITY;
                    int bit = 1 << d;
                    for (int mask = 0; mask < 512; mask++) {
                        if ((mask & bit) != 0 || !Double.isFinite(forward[i][mask])) continue;
                        double suffix = backward[i + 1][511 ^ (mask | bit)];
                        if (Double.isFinite(suffix))
                            forced = Math.max(forced, forward[i][mask] + weight[i][d] + suffix);
                    }
                    if (Double.isFinite(forced))
                        projected[cell * 9 + d] += 0.5 * (forced - optimum) / 3.0;
                }
            }
        }
        return projected;
    }

    private static boolean valid(String puzzle, IntVar[] cells) {
        for (int i = 0; i < 81; i++) {
            if (puzzle.charAt(i) != '0' && puzzle.charAt(i) != '.'
                    && cells[i].getValue() != puzzle.charAt(i) - '0') return false;
        }
        for (int unit = 0; unit < 27; unit++) {
            int bits = 0;
            for (int j = 0; j < 9; j++) {
                int r, c;
                if (unit < 9) { r = unit; c = j; }
                else if (unit < 18) { r = j; c = unit - 9; }
                else { r = 3 * ((unit - 18) / 3) + j / 3;
                       c = 3 * ((unit - 18) % 3) + j % 3; }
                bits |= 1 << cells[r * 9 + c].getValue();
            }
            if (bits != 0x3fe) return false;
        }
        return true;
    }

    private static double[] parseScores(String text) {
        if (text == null || text.isEmpty()) return null;
        String[] fields = text.split(",");
        if (fields.length != 729) throw new IllegalArgumentException("Expected 729 scores");
        double[] result = new double[729];
        for (int i = 0; i < 729; i++) result[i] = Double.parseDouble(fields[i]);
        return result;
    }

    private static String snapshot(IntVar[] cells) {
        StringBuilder result = new StringBuilder(81);
        for (IntVar cell : cells)
            result.append(cell.isInstantiated() ? cell.getValue() : 0);
        return result.toString();
    }

    private static void solve(int id, String puzzle, String expectedState, double[] scores,
                              String strategy, double parseMs, long triggerNodes,
                              double confidenceThreshold, double temperature) {
        if (puzzle.length() != 81) throw new IllegalArgumentException("Expected 81 digits");
        long start = System.nanoTime();
        Model model = new Model("Sudoku");
        IntVar[] cells = new IntVar[81];
        for (int i = 0; i < 81; i++) {
            int given = puzzle.charAt(i) == '.' ? 0 : puzzle.charAt(i) - '0';
            cells[i] = given == 0 ? model.intVar("x" + i, 1, 9)
                                  : model.intVar("x" + i, given);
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
        Solver solver = model.getSolver();
        final int[] priorConsultations = {0};
        final String[] modelInput = {""};
        final StringBuilder actions = new StringBuilder();
        String rootFeatures = "";
        if (strategy.equals("probe") || strategy.equals("projected")
                || strategy.equals("features")) {
            try {
                solver.propagate();
            } catch (ContradictionException error) {
                throw new IllegalArgumentException("Inconsistent puzzle at row " + id, error);
            }
            if (strategy.equals("features")) {
                int[] counts = new int[10];
                for (IntVar cell : cells) counts[cell.getDomainSize()]++;
                StringBuilder features = new StringBuilder();
                for (int size = 1; size <= 9; size++) {
                    if (size > 1) features.append(';');
                    features.append(counts[size]);
                }
                rootFeatures = features.toString();
            } else if (strategy.equals("probe")) {
                modelInput[0] = snapshot(cells);
                solver.limitNode(triggerNodes);
            } else {
                if (scores == null) throw new IllegalArgumentException("projected requires scores");
                scores = projectScores(scores, cells);
            }
        }
        final double[] valueScores = scores;
        switch (strategy) {
            case "rl":
                if (scores == null || temperature <= 0)
                    throw new IllegalArgumentException("rl requires scores and positive temperature");
                solver.limitNode(500);
                java.util.Random random = new java.util.Random(triggerNodes + 1000003L * id);
                solver.setSearch(Search.intVarSearch(new DomOverWDeg<>(cells, 0L), var -> {
                    int cell = Integer.parseInt(var.getName().substring(1));
                    StringBuilder domain = new StringBuilder();
                    double maximum = Double.NEGATIVE_INFINITY;
                    for (int digit = var.getLB(); digit <= 9; digit = var.nextValue(digit)) {
                        if (digit > 9) break;
                        domain.append(digit);
                        maximum = Math.max(maximum, valueScores[cell * 9 + digit - 1] / temperature);
                    }
                    double total = 0;
                    for (int k = 0; k < domain.length(); k++)
                        total += Math.exp(valueScores[cell * 9 + domain.charAt(k) - '1']
                                          / temperature - maximum);
                    double threshold = random.nextDouble() * total;
                    int chosen = domain.charAt(domain.length() - 1) - '0';
                    for (int k = 0; k < domain.length(); k++) {
                        int digit = domain.charAt(k) - '0';
                        threshold -= Math.exp(valueScores[cell * 9 + digit - 1]
                                              / temperature - maximum);
                        if (threshold <= 0) { chosen = digit; break; }
                    }
                    if (actions.length() > 0) actions.append(';');
                    actions.append(cell).append(':').append(domain).append(':').append(chosen);
                    return chosen;
                }, cells));
                break;
            case "trace":
                if (expectedState == null || expectedState.length() != 81)
                    throw new IllegalArgumentException("trace requires a validated solution");
                final int[] traced = {0};
                final java.util.Set<String> seenStates = new java.util.HashSet<>();
                solver.setSearch(Search.intVarSearch(new DomOverWDeg<>(cells, 0L), var -> {
                    if (traced[0] < 4) {
                        boolean onSolutionPath = true;
                        for (int i = 0; i < 81; i++)
                            if (cells[i].isInstantiated()
                                    && cells[i].getValue() != expectedState.charAt(i) - '0') {
                                onSolutionPath = false;
                                break;
                            }
                        int cell = Integer.parseInt(var.getName().substring(1));
                        int correct = expectedState.charAt(cell) - '0';
                        String state = snapshot(cells);
                        if (onSolutionPath && var.contains(correct) && var.getDomainSize() > 1
                                && seenStates.add(state + ":" + cell)) {
                            StringBuilder domain = new StringBuilder();
                            for (int digit = var.getLB(); digit <= 9; digit = var.nextValue(digit)) {
                                if (digit > 9) break;
                                domain.append(digit);
                            }
                            System.out.printf(Locale.ROOT, "%d,%s,%d,%s,%d%n", id,
                                    state, cell, domain, correct);
                            traced[0]++;
                        }
                    }
                    return var.getLB();
                }, cells));
                break;
            case "cost":
                if (triggerNodes < 1) throw new IllegalArgumentException("cost requires node cap");
                solver.limitNode(triggerNodes);
                solver.setSearch(Search.domOverWDegSearch(cells));
                break;
            case "domwdeg": solver.setSearch(Search.domOverWDegSearch(cells)); break;
            case "domwdeg_ref": solver.setSearch(Search.domOverWDegRefSearch(cells)); break;
            case "activity": solver.setSearch(Search.activityBasedSearch(cells)); break;
            case "conflict_history": solver.setSearch(Search.conflictHistorySearch(cells)); break;
            case "pick_on_dom": solver.setSearch(Search.pickOnDom(cells)); break;
            case "last_conflict": solver.setSearch(Search.lastConflict(Search.domOverWDegSearch(cells))); break;
            case "probe": solver.setSearch(Search.domOverWDegSearch(cells)); break;
            case "features": solver.setSearch(Search.domOverWDegSearch(cells)); break;
            case "native_custom":
                solver.setSearch(Search.intVarSearch(new DomOverWDeg<>(cells, 0L),
                        var -> var.getLB(), cells));
                break;
            case "capture":
            case "hybrid":
            case "hybrid_root":
                if (triggerNodes < 1) throw new IllegalArgumentException("Positive trigger required");
                if (!strategy.equals("capture") && (scores == null || expectedState == null))
                    throw new IllegalArgumentException("hybrid requires scores and expected state");
                if (strategy.equals("hybrid_root") && !expectedState.equals(puzzle))
                    throw new IllegalArgumentException("hybrid_root must score the original puzzle");
                IntValueSelector switchingSelector = var -> {
                    if (modelInput[0].isEmpty() && solver.getNodeCount() >= triggerNodes) {
                        modelInput[0] = snapshot(cells);
                        if (strategy.equals("hybrid") && !modelInput[0].equals(expectedState))
                            throw new IllegalStateException("Model query state mismatch at puzzle " + id);
                    }
                    if (strategy.equals("capture") || modelInput[0].isEmpty())
                        return var.getLB();
                    priorConsultations[0]++;
                    int cell = Integer.parseInt(var.getName().substring(1));
                    int best = var.getLB();
                    double bestScore = Double.NEGATIVE_INFINITY;
                    for (int digit = var.getLB(); digit <= 9; digit = var.nextValue(digit)) {
                        if (digit > 9) break;
                        double score = valueScores[cell * 9 + digit - 1];
                        if (score > bestScore) { bestScore = score; best = digit; }
                    }
                    return best;
                };
                solver.setSearch(Search.intVarSearch(new DomOverWDeg<>(cells, 0L),
                        switchingSelector, cells));
                break;
            case "prior":
            case "root_prior":
            case "projected":
            case "confidence":
            case "impact":
                if (scores == null) throw new IllegalArgumentException("prior requires scores");
                final boolean[] firstChoice = {true};
                IntValueSelector selector = var -> {
                    if (strategy.equals("root_prior") && !firstChoice[0]) return var.getLB();
                    firstChoice[0] = false;
                    priorConsultations[0]++;
                    int cell = Integer.parseInt(var.getName().substring(1));
                    int best = var.getLB();
                    double bestScore = Double.NEGATIVE_INFINITY;
                    for (int digit = var.getLB(); digit <= 9; digit = var.nextValue(digit)) {
                        if (digit > 9) break;
                        double score = strategy.equals("impact")
                                ? impactScore(cell, digit, cells, valueScores, confidenceThreshold)
                                : valueScores[cell * 9 + digit - 1];
                        if (score > bestScore) { bestScore = score; best = digit; }
                    }
                    if (strategy.equals("confidence") && best != var.getLB()) {
                        double mass = 0;
                        for (int digit = var.getLB(); digit <= 9; digit = var.nextValue(digit)) {
                            if (digit > 9) break;
                            mass += Math.exp(valueScores[cell * 9 + digit - 1] - bestScore);
                        }
                        if (1.0 / mass < confidenceThreshold) return var.getLB();
                    }
                    return best;
                };
                solver.setSearch(Search.intVarSearch(new DomOverWDeg<>(cells, 0L), selector, cells));
                break;
            default: throw new IllegalArgumentException("Unknown strategy: " + strategy);
        }
        boolean solved = solver.solve();
        boolean correct = solved && valid(puzzle, cells);
        if (strategy.equals("trace")) {
            if (!correct || !snapshot(cells).equals(expectedState))
                throw new IllegalStateException("Trace solution mismatch at puzzle " + id);
            return;
        }
        StringBuilder solution = new StringBuilder(81);
        if (solved) for (IntVar cell : cells) solution.append(cell.getValue());
        long elapsed = System.nanoTime() - start;
        System.out.printf(Locale.ROOT, "%d,%s,%b,%b,%.3f,%.3f,%d,%d,%d,%d,%s,%s,%s,%s%n", id, strategy,
                solved, correct, elapsed / 1e6, parseMs, solver.getNodeCount(),
                solver.getDecisionCount(), solver.getBackTrackCount(), priorConsultations[0], solution, modelInput[0],
                rootFeatures, actions);
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 4)
            throw new IllegalArgumentException("Usage: ChocoSudoku INPUT.tsv|INPUT.bin STRATEGY [ARG] [TEMPERATURE]");
        long triggerNodes = args.length >= 3 && !args[1].equals("confidence")
                && !args[1].equals("impact")
                ? Long.parseLong(args[2]) : 0;
        double confidenceThreshold = args.length >= 3 && (args[1].equals("confidence")
                || args[1].equals("impact"))
                ? Double.parseDouble(args[2]) : 0.0;
        double temperature = args.length == 4 ? Double.parseDouble(args[3]) : 0.75;
        if ((args[1].equals("probe") || args[1].equals("capture")
                || args[1].equals("hybrid") || args[1].equals("hybrid_root")) && triggerNodes < 1)
            throw new IllegalArgumentException("probe/capture/hybrid requires a positive node count");
        if (args[1].equals("trace"))
            System.out.println("id,state,cell,domain,correct");
        else
            System.out.println("id,strategy,solved,valid,solve_ms,parse_ms,nodes,decisions,backtracks,prior_consultations,solution,model_input,root_features,actions");
        if (args[0].endsWith(".bin")) {
            try (DataInputStream input = new DataInputStream(
                    new BufferedInputStream(new FileInputStream(args[0]), 65536))) {
                int magic = input.readInt();
                if (magic != 0x44494253 && magic != 0x44494232)
                    throw new IOException("Invalid DiBS binary file");
                int count = input.readInt();
                for (int id = 0; id < count; id++) {
                    long parseStart = System.nanoTime();
                    byte[] puzzleBytes = new byte[81];
                    input.readFully(puzzleBytes);
                    String expectedState = null;
                    if (magic == 0x44494232) {
                        byte[] stateBytes = new byte[81];
                        input.readFully(stateBytes);
                        expectedState = new String(stateBytes, StandardCharsets.US_ASCII);
                    }
                    double[] scores = (args[1].equals("prior") || args[1].equals("projected")
                            || args[1].equals("root_prior")
                            || args[1].equals("confidence")
                            || args[1].equals("impact") || args[1].equals("rl")
                            || args[1].equals("hybrid") || args[1].equals("hybrid_root"))
                            ? new double[729] : null;
                    for (int j = 0; j < 729; j++) {
                        float value = input.readFloat();
                        if (scores != null) scores[j] = value;
                    }
                    double parseMs = (System.nanoTime() - parseStart) / 1e6;
                    solve(id, new String(puzzleBytes, StandardCharsets.US_ASCII), expectedState,
                            scores, args[1], parseMs, triggerNodes, confidenceThreshold, temperature);
                }
            }
            return;
        }
        try (BufferedReader input = new BufferedReader(new FileReader(args[0]))) {
            long workStart = System.nanoTime();
            String line;
            int id = 0;
            while ((line = input.readLine()) != null) {
                if (line.isEmpty() || line.startsWith("#")) continue;
                String[] fields = line.split("\\t", 2);
                long parseStart = System.nanoTime();
                double[] scores = (args[1].equals("prior") || args[1].equals("projected")
                        || args[1].equals("root_prior")
                        || args[1].equals("confidence") || args[1].equals("impact"))
                        && fields.length == 2
                        ? parseScores(fields[1]) : null;
                double parseMs = (System.nanoTime() - parseStart) / 1e6;
                solve(id++, fields[0], args[1].equals("trace") && fields.length == 2
                        ? fields[1] : null, scores, args[1], parseMs, triggerNodes,
                        confidenceThreshold, temperature);
            }
            System.err.printf(Locale.ROOT, "WORK_MS,%.3f%n",
                    (System.nanoTime() - workStart) / 1e6);
        }
    }
}
