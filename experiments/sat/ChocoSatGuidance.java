import java.io.*;
import java.util.*;
import org.chocosolver.solver.*;
import org.chocosolver.solver.variables.*;
import org.chocosolver.solver.search.strategy.Search;
import org.chocosolver.solver.search.strategy.selectors.variables.DomOverWDeg;
import org.chocosolver.solver.search.strategy.selectors.values.IntValueSelector;
import org.chocosolver.solver.search.strategy.selectors.variables.VariableSelector;

/** Resident Boolean CSP SAT runner; CP/LCG share clauses and variable order. */
public final class ChocoSatGuidance {
    static final class Formula {
        int n;
        List<int[]> clauses=new ArrayList<>();
    }
    static Formula read(String path) throws Exception {
        Formula f=new Formula();
        ArrayList<Integer> pending=new ArrayList<>();
        int expected=-1;
        try(BufferedReader r=new BufferedReader(new FileReader(path))) {
            String line;
            while((line=r.readLine())!=null) {
                line=line.trim();
                if(line.isEmpty() || line.startsWith("c"))continue;
                String[] t=line.split("\\s+");
                if(t[0].equals("p")){f.n=Integer.parseInt(t[2]);expected=Integer.parseInt(t[3]);continue;}
                for(String s:t) {
                    int lit=Integer.parseInt(s);
                    if(lit==0){f.clauses.add(pending.stream().mapToInt(Integer::intValue).toArray());pending.clear();}
                    else {if(Math.abs(lit)>f.n)throw new IllegalArgumentException("Literal out of range");pending.add(lit);}
                }
            }
        }
        if(!pending.isEmpty() || f.clauses.size()!=expected)throw new IllegalArgumentException("Bad DIMACS");
        return f;
    }
    static String solve(String fid, Formula f, int[] phases, String mode, boolean lcg, double timeout) {
        long start=System.nanoTime();
        Model model=new Model("SAT as Boolean CSP",SettingsBuilder.init().setEnableSAT(false).setLCG(lcg).build());
        BoolVar[] x=model.boolVarArray("x",f.n);
        for(int[] clause:f.clauses) {
            BoolVar[] literals=new BoolVar[clause.length];
            for(int j=0;j<clause.length;j++) {
                int lit=clause[j];literals[j]=lit>0?x[lit-1]:x[-lit-1].not();
            }
            if(literals.length==0)model.falseConstraint().post();
            else model.sum(literals,">=",1).post();
        }
        Map<Integer,Integer> index=new HashMap<>();
        for(int i=0;i<x.length;i++)index.put(x[i].getId(),i);
        boolean repairMode=mode.equals("repair") || mode.equals("frontier_repair");
        List<List<Integer>> occurrences=new ArrayList<>();
        if(repairMode) {
            for(int i=0;i<f.n;i++)occurrences.add(new ArrayList<>());
            for(int c=0;c<f.clauses.size();c++) {
                Set<Integer> unique=new HashSet<>();
                for(int lit:f.clauses.get(c))unique.add(Math.abs(lit)-1);
                for(int i:unique)occurrences.get(i).add(c);
            }
        }
        long[] supportChecks={0};
        boolean[] seen=new boolean[f.n];
        boolean[] first={false};
        long[] advice={0};
        int[] rootFixed={-1};
        IntValueSelector values=var->{
            if(rootFixed[0]<0) {
                rootFixed[0]=0;
                for(BoolVar v:x)if(v.isInstantiated())rootFixed[0]++;
            }
            int i=index.get(var.getId());
            if(mode.equals("positive"))return var.getUB();
            if(repairMode) {
                int score0=0,score1=0;
                for(int c:occurrences.get(i)) {
                    boolean otherTrue=false,positive=false,negative=false;
                    for(int lit:f.clauses.get(c)) {
                        supportChecks[0]++;
                        int j=Math.abs(lit)-1;
                        if(j==i){if(lit>0)positive=true;else negative=true;continue;}
                        int value=x[j].isInstantiated()?x[j].getValue():(phases[j]>0?1:0);
                        if((value==1)==(lit>0)){otherTrue=true;break;}
                    }
                    if(!otherTrue){if(positive)score1++;if(negative)score0++;}
                }
                advice[0]++;
                if(score1>score0)return 1;
                if(score0>score1)return 0;
                return phases[i]>0?1:0;
            }
            boolean guided=mode.equals("model_all") ||
                (mode.equals("model_once") && !seen[i]) ||
                (mode.equals("model_first") && !first[0]);
            seen[i]=true;first[0]=true;
            if(guided) {
                advice[0]++;
                int value=phases[i]>0?1:0;
                if(var.contains(value))return value;
            }
            return var.getLB();
        };
        Solver solver=model.getSolver();
        if(solver.isLCG()!=lcg)throw new IllegalStateException("LCG configuration mismatch");
        DomOverWDeg<IntVar> base=new DomOverWDeg<>(x,0L);
        VariableSelector<IntVar> variables=base;
        if(mode.equals("frontier_repair")) {
            variables=new VariableSelector<IntVar>() {
                public boolean init(){return base.init();}
                public void remove(){base.remove();}
                public IntVar getVariable(IntVar[] vars) {
                    IntVar fallback=base.getVariable(vars);
                    if(fallback==null)return null;
                    int[] frontier=new int[f.n];
                    for(int[] clause:f.clauses) {
                        boolean satisfied=false;
                        for(int lit:clause) {
                            supportChecks[0]++;
                            int j=Math.abs(lit)-1;
                            int value=x[j].isInstantiated()?x[j].getValue():(phases[j]>0?1:0);
                            if((value==1)==(lit>0)){satisfied=true;break;}
                        }
                        if(!satisfied)for(int lit:clause)if(!x[Math.abs(lit)-1].isInstantiated())
                            frontier[Math.abs(lit)-1]++;
                    }
                    int selected=index.get(fallback.getId());
                    for(int i=0;i<f.n;i++)if(!x[i].isInstantiated() && frontier[i]>frontier[selected])selected=i;
                    return x[selected];
                }
            };
        }
        solver.setSearch(Search.intVarSearch(variables,values,x));
        solver.limitTime((long)(timeout*1000));
        long searchStart=System.nanoTime();
        boolean sat=solver.solve();
        long finish=System.nanoTime();
        String status=sat?"SAT":solver.isStopCriterionMet()?"TIMEOUT":"UNSAT";
        if(sat) {
            for(int[] clause:f.clauses) {
                boolean ok=false;
                for(int lit:clause)if((x[Math.abs(lit)-1].getValue()==1)==(lit>0)){ok=true;break;}
                if(!ok)throw new IllegalStateException("Invalid SAT assignment");
            }
        }
        return String.format(Locale.ROOT,
            "{\"id\":%s,\"engine\":\"%s\",\"variant\":\"%s\",\"status\":\"%s\",\"work_ms\":%.6f,\"search_ms\":%.6f,\"nodes\":%d,\"decisions\":%d,\"backtracks\":%d,\"failures\":%d,\"advice_queries\":%d,\"support_checks\":%d,\"root_fixed\":%d,\"root_solved\":%s}",
            fid,lcg?"LCG":"CP",mode,status,(finish-start)/1e6,(finish-searchStart)/1e6,
            solver.getNodeCount(),solver.getDecisionCount(),solver.getBackTrackCount(),solver.getFailCount(),advice[0],supportChecks[0],
            rootFixed[0],solver.getDecisionCount()==0 && !status.equals("TIMEOUT")?"true":"false");
    }
    public static void main(String[] args) throws Exception {
        Formula warm=new Formula();warm.n=2;warm.clauses.add(new int[]{1,2});
        for(int i=0;i<8;i++)solve("0",warm,new int[]{1,-1},"model_once",i%2==1,1.);
        System.out.println("READY");System.out.flush();
        BufferedReader input=new BufferedReader(new InputStreamReader(System.in));
        String line;
        while((line=input.readLine())!=null) {
            if(line.equals("QUIT"))break;
            String[] a=line.split("\t");
            Formula f=read(a[1]);
            int[] phases=Arrays.stream(a[2].split(",")).mapToInt(Integer::parseInt).toArray();
            if(phases.length!=f.n)throw new IllegalArgumentException("Phase length mismatch");
            System.out.println(solve(a[0],f,phases,a[3],Boolean.parseBoolean(a[4]),Double.parseDouble(a[5])));
            System.out.flush();
        }
    }
}
