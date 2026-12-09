#include <gecode/int.hh>
#include <gecode/search.hh>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace Gecode;

class SudokuSpace : public Space {
 public:
  IntVarArray x;

  SudokuSpace(const std::string& puzzle, IntPropLevel level)
      : x(*this, 81, 1, 9) {
    if (puzzle.size() != 81) throw std::runtime_error("Puzzle must have 81 digits");
    for (int i = 0; i < 81; ++i) {
      if (puzzle[i] < '0' || puzzle[i] > '9') throw std::runtime_error("Invalid clue");
      if (puzzle[i] != '0') rel(*this, x[i], IRT_EQ, puzzle[i] - '0');
    }
    for (int unit = 0; unit < 9; ++unit) {
      IntVarArgs row(9), col(9), box(9);
      for (int j = 0; j < 9; ++j) {
        row[j] = x[unit * 9 + j];
        col[j] = x[j * 9 + unit];
        box[j] = x[(3 * (unit / 3) + j / 3) * 9 + 3 * (unit % 3) + j % 3];
      }
      distinct(*this, row, level);
      distinct(*this, col, level);
      distinct(*this, box, level);
    }
    branch(*this, x, INT_VAR_AFC_SIZE_MAX(0.99), INT_VAL_MIN());
  }

  SudokuSpace(SudokuSpace& other) : Space(other) { x.update(*this, other.x); }
  Space* copy() override { return new SudokuSpace(*this); }

  std::string answer() const {
    std::string result;
    result.reserve(81);
    for (int i = 0; i < 81; ++i) result.push_back(static_cast<char>('0' + x[i].val()));
    return result;
  }
};

static double milliseconds(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count();
}

int main(int argc, char** argv) {
  if (argc != 4 || (std::string(argv[3]) != "bnd" && std::string(argv[3]) != "dom")) {
    std::cerr << "Usage: NativeGecodeSudoku INPUT.tsv OUTPUT.csv {bnd|dom}\n";
    return 2;
  }
  const IntPropLevel level = std::string(argv[3]) == "bnd" ? IPL_BND : IPL_DOM;
  std::ifstream input(argv[1]);
  std::ofstream output(argv[2]);
  if (!input || !output) return 2;
  output << "id,valid,build_ms,search_ms,nodes,failures\n";
  auto work_start = std::chrono::steady_clock::now();
  double build_sum = 0.0, search_sum = 0.0;
  unsigned long long node_sum = 0, fail_sum = 0;
  std::string line;
  int count = 0;
  while (std::getline(input, line)) {
    const auto tab = line.find('\t');
    if (tab == std::string::npos) throw std::runtime_error("Missing expected solution");
    const std::string puzzle = line.substr(0, tab);
    const std::string expected = line.substr(tab + 1);
    auto started = std::chrono::steady_clock::now();
    auto* root = new SudokuSpace(puzzle, level);
    const double build_ms = milliseconds(started);
    started = std::chrono::steady_clock::now();
    DFS<SudokuSpace> search(root);
    SudokuSpace* solved = search.next();
    const double search_ms = milliseconds(started);
    if (solved == nullptr || solved->answer() != expected)
      throw std::runtime_error("Unsolved or wrong answer at puzzle " + std::to_string(count));
    const auto stats = search.statistics();
    output << count << ",1," << std::fixed << std::setprecision(6)
           << build_ms << ',' << search_ms << ',' << stats.node << ',' << stats.fail << '\n';
    build_sum += build_ms;
    search_sum += search_ms;
    node_sum += stats.node;
    fail_sum += stats.fail;
    delete solved;
    ++count;
  }
  output.flush();
  const double work_ms = milliseconds(work_start);
  std::cerr << std::fixed << std::setprecision(3)
            << "WORK_MS," << count << ',' << work_ms << ',' << build_sum << ','
            << search_sum << ',' << node_sum << ',' << fail_sum << '\n';
  return 0;
}
