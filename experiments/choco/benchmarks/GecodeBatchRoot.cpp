#include <gecode/int.hh>
#include <gecode/search.hh>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Gecode;
using Clock = std::chrono::steady_clock;

class Sudoku : public Space {
 public:
  IntVarArray x;
  Sudoku(const std::string& puzzle) : x(*this, 81, 1, 9) {
    for (int i = 0; i < 81; ++i)
      if (puzzle[i] != '0') rel(*this, x[i], IRT_EQ, puzzle[i] - '0');
    for (int u = 0; u < 9; ++u) {
      IntVarArgs row(9), col(9), box(9);
      for (int j = 0; j < 9; ++j) {
        row[j] = x[u * 9 + j];
        col[j] = x[j * 9 + u];
        box[j] = x[(3 * (u / 3) + j / 3) * 9 + 3 * (u % 3) + j % 3];
      }
      distinct(*this, row, IPL_BND);
      distinct(*this, col, IPL_BND);
      distinct(*this, box, IPL_BND);
    }
  }
  Sudoku(Sudoku& other) : Space(other) { x.update(*this, other.x); }
  Space* copy() override { return new Sudoku(*this); }
  std::string answer() const {
    std::string s;
    for (int i = 0; i < 81; ++i) s.push_back('0' + x[i].val());
    return s;
  }
};

struct Item {
  std::string puzzle, expected;
  Sudoku* root;
  int cell;
  double build_ms;
};

static double ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void write_count(uint32_t n) {
  unsigned char b[4] = {static_cast<unsigned char>(n >> 24),
                        static_cast<unsigned char>(n >> 16),
                        static_cast<unsigned char>(n >> 8),
                        static_cast<unsigned char>(n)};
  std::cout.write(reinterpret_cast<char*>(b), 4);
}

static void write_record(const Item& item) {
  std::cout.write(item.puzzle.data(), 81);
  for (int i = 0; i < 81; ++i)
    std::cout.put(item.root->x[i].assigned() ? '0' + item.root->x[i].val() : '0');
  for (int i = 0; i < 81; ++i) {
    uint16_t mask = 0;
    for (IntVarValues v(item.root->x[i]); v(); ++v) mask |= uint16_t(1) << v.val();
    std::cout.put(static_cast<char>(mask >> 8));
    std::cout.put(static_cast<char>(mask));
  }
  std::cout.put(static_cast<char>(item.cell));
}

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "Usage: GecodeBatchRoot input.tsv output.csv batch-size native|root\n";
    return 2;
  }
  const int batch_size = std::stoi(argv[3]);
  const std::string mode = argv[4];
  if (batch_size < 1 || (mode != "native" && mode != "root")) return 2;
  std::ifstream input(argv[1]);
  std::ofstream output(argv[2]);
  output << "id,valid,nodes,failures,build_ms,solve_ms,cell,value,root_match,time_ms\n";
  auto work_start = Clock::now();
  std::string line;
  int id = 0;
  while (input) {
    std::vector<Item> batch;
    while (static_cast<int>(batch.size()) < batch_size && std::getline(input, line)) {
      size_t tab = line.find('\t');
      if (tab == std::string::npos || tab != 81 || line.size() < 163)
        throw std::runtime_error("Bad input row");
      auto start = Clock::now();
      auto* root = new Sudoku(line.substr(0, 81));
      if (root->status() == SS_FAILED) throw std::runtime_error("Invalid puzzle");
      int cell = -1, size = 10;
      for (int i = 0; i < 81; ++i)
        if (!root->x[i].assigned() && root->x[i].size() < size) {
          cell = i;
          size = root->x[i].size();
        }
      batch.push_back({line.substr(0, 81), line.substr(tab + 1, 81), root,
                       cell, ms(start)});
    }
    if (batch.empty()) break;
    if (mode == "root") {
      write_count(batch.size());
      for (const auto& item : batch) write_record(item);
      std::cout.flush();
    }
    std::vector<unsigned char> chosen(batch.size(), 0);
    if (mode == "root") {
      std::cin.read(reinterpret_cast<char*>(chosen.data()), chosen.size());
      if (std::cin.gcount() != static_cast<std::streamsize>(chosen.size()))
        throw std::runtime_error("Missing guidance reply");
    }
    for (size_t j = 0; j < batch.size(); ++j) {
      auto& item = batch[j];
      auto started = Clock::now();
      int value = 0;
      auto actual_root_cell = std::make_shared<int>(-1);
      if (item.cell >= 0 && mode == "root") {
        value = chosen[j];
        if (!item.root->x[item.cell].in(value))
          throw std::runtime_error("Illegal root value at " + std::to_string(id));
        branch(*item.root, item.root->x, INT_VAR_AFC_SIZE_MAX(0.99), INT_VAL(
            [value, cell=item.cell, actual_root_cell](const Space&, IntVar x, int i) {
              if (*actual_root_cell < 0) {
                *actual_root_cell = i;
                return i == cell && x.in(value) ? value : x.min();
              }
              return x.min();
            }));
      } else {
        branch(*item.root, item.root->x, INT_VAR_AFC_SIZE_MAX(0.99), INT_VAL_MIN());
      }
      DFS<Sudoku> search(item.root);
      Sudoku* solved = search.next();
      const double solve_ms = ms(started);
      if (!solved || solved->answer() != item.expected)
        throw std::runtime_error("Wrong solution at " + std::to_string(id));
      const auto stats = search.statistics();
      output << id << ",1," << stats.node << ',' << stats.fail << ','
             << std::fixed << std::setprecision(6) << item.build_ms << ','
             << solve_ms << ',' << item.cell << ',' << value << ','
             << (item.cell < 0 || *actual_root_cell == item.cell ? 1 : 0) << ','
             << ms(work_start) << '\n';
      delete solved;
      ++id;
    }
  }
  write_count(0);
  std::cout.flush();
  output.flush();
  std::cerr << std::fixed << std::setprecision(3) << "WORK_MS," << id << ','
            << ms(work_start) << '\n';
}
