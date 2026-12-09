#include <gecode/int.hh>
#include <gecode/search.hh>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <vector>
using namespace Gecode;
struct Problem {
  int n=0;std::vector<std::vector<int>> clauses,occ;
  std::vector<int> phase;
};
struct SatSpace:Space {
  BoolVarArray x;std::shared_ptr<Problem> p;
  std::shared_ptr<std::vector<unsigned char>> seen;
  std::shared_ptr<bool> first;
  std::string mode;
  SatSpace(std::shared_ptr<Problem> q,const std::string& m):x(*this,q->n,0,1),p(q),
    seen(std::make_shared<std::vector<unsigned char>>(q->n,0)),first(std::make_shared<bool>(false)),mode(m) {
    for(auto& c:p->clauses) {
      BoolVarArgs pos,neg;
      for(int lit:c)if(lit>0)pos<<x[lit-1];else neg<<x[-lit-1];
      clause(*this,BOT_OR,pos,neg,1);
    }
    branch(*this,x,BOOL_VAR_AFC_MAX(.99),BOOL_VAL([](const Space& h,BoolVar v,int i) {
      const SatSpace& s=static_cast<const SatSpace&>(h);
      if(s.mode=="positive")return v.max();
      if(s.mode=="repair") {
        int a=0,b=0;
        for(int ci:s.p->occ[i]) {
          bool other=false,pos=false,neg=false;
          for(int lit:s.p->clauses[ci]) {
            int j=std::abs(lit)-1;
            if(j==i){if(lit>0)pos=true;else neg=true;continue;}
            int value=s.x[j].assigned()?s.x[j].val():(s.p->phase[j]>0?1:0);
            if((value==1)==(lit>0)){other=true;break;}
          }
          if(!other){if(pos)b++;if(neg)a++;}
        }
        return b>a?1:a>b?0:s.p->phase[i]>0?1:0;
      }
      bool use=s.mode=="model_all" || (s.mode=="model_once"&&!(*s.seen)[i]) ||
               (s.mode=="model_first"&&!(*s.first));
      (*s.seen)[i]=1;*s.first=true;
      return use?(s.p->phase[i]>0?1:0):v.min();
    }));
  }
  SatSpace(SatSpace& s):Space(s),p(s.p),seen(s.seen),first(s.first),mode(s.mode){x.update(*this,s.x);}
  Space* copy() override{return new SatSpace(*this);}
};
static std::shared_ptr<Problem> read(const std::string& path,const std::string& phases) {
  auto p=std::make_shared<Problem>();std::ifstream in(path);std::string line;int expected=-1;
  std::vector<int> pending;
  while(std::getline(in,line)) {
    std::istringstream row(line);std::string first;if(!(row>>first)||first=="c")continue;
    if(first=="p"){std::string cnf;row>>cnf>>p->n>>expected;continue;}
    row.clear();row.str(line);int lit;
    while(row>>lit)if(lit)pending.push_back(lit);else{p->clauses.push_back(pending);pending.clear();}
  }
  if(!pending.empty()||int(p->clauses.size())!=expected)throw std::runtime_error("Bad DIMACS");
  std::istringstream ph(phases);std::string value;
  while(std::getline(ph,value,','))p->phase.push_back(std::stoi(value));
  if(int(p->phase.size())!=p->n)throw std::runtime_error("Bad advice size");
  p->occ.resize(p->n);
  for(size_t c=0;c<p->clauses.size();c++) {
    std::set<int> used;
    for(int lit:p->clauses[c]){int i=std::abs(lit)-1;if(i<0||i>=p->n)throw std::runtime_error("Bad literal");used.insert(i);}
    for(int i:used)p->occ[i].push_back(c);
  }
  return p;
}
int main() {
  std::cout<<"READY"<<std::endl;std::string line;
  while(std::getline(std::cin,line)) {
    if(line=="QUIT")break;
    std::vector<std::string> fields;std::istringstream input(line);std::string t;
    while(std::getline(input,t,'\t'))fields.push_back(t);
    if(fields.size()!=6)throw std::runtime_error("Bad request");
    auto p=read(fields[1],fields[2]);auto start=std::chrono::steady_clock::now();
    SatSpace* root=new SatSpace(p,fields[3]);
    auto searchStart=std::chrono::steady_clock::now();
    Search::TimeStop stop(std::stod(fields[5])*1000);
    Search::Options options;options.threads=1;options.clone=true;options.stop=&stop;
    DFS<SatSpace> search(root,options);delete root;
    std::unique_ptr<SatSpace> solution(search.next());
    auto end=std::chrono::steady_clock::now();auto stats=search.statistics();
    if(solution)for(auto& c:p->clauses) {
      bool ok=false;for(int lit:c)if((solution->x[std::abs(lit)-1].val()==1)==(lit>0)){ok=true;break;}
      if(!ok)throw std::runtime_error("Invalid SAT assignment");
    }
    auto ms=[](auto duration){return std::chrono::duration<double,std::milli>(duration).count();};
    std::string status=solution?"SAT":search.stopped()?"TIMEOUT":"UNSAT";
    std::cout<<"{\"id\":"<<fields[0]<<",\"engine\":\"Gecode\",\"variant\":\""<<fields[3]
      <<"\",\"status\":\""<<status<<"\",\"work_ms\":"<<ms(end-start)
      <<",\"search_ms\":"<<ms(end-searchStart)<<",\"nodes\":"<<stats.node
      <<",\"decisions\":null,\"backtracks\":"<<stats.backtrack<<",\"failures\":"<<stats.fail
      <<",\"propagations\":"<<stats.propagate<<"}"<<std::endl;
  }
}
