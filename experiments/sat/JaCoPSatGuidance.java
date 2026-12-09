import java.io.*;
import java.util.*;
import org.jacop.core.*;
import org.jacop.constraints.LinearInt;
import org.jacop.search.*;

/** Native JaCoP weighted-degree search, with optional global/local value advice. */
public final class JaCoPSatGuidance {
    static String solve(String id,ChocoSatGuidance.Formula f,int[] hints,String mode,double seconds) {
        long start=System.nanoTime();
        Store store=new Store();
        IntVar[] x=new IntVar[f.n];
        for(int i=0;i<f.n;i++)x[i]=new BooleanVar(store,"x"+i);
        boolean empty=false;
        for(int[] clause:f.clauses) {
            if(clause.length==0){empty=true;continue;}
            IntVar[] vars=new IntVar[clause.length];int[] coeff=new int[clause.length];int negative=0;
            for(int j=0;j<clause.length;j++) {
                vars[j]=x[Math.abs(clause[j])-1];coeff[j]=clause[j]>0?1:-1;
                if(clause[j]<0)negative++;
            }
            store.impose(new LinearInt(store,vars,coeff,">=",1-negative));
        }
        Map<IntVar,Integer> index=new IdentityHashMap<>();
        for(int i=0;i<f.n;i++)index.put(x[i],i);
        List<List<Integer>> occurrence=new ArrayList<>();
        for(int i=0;i<f.n;i++)occurrence.add(new ArrayList<>());
        for(int c=0;c<f.clauses.size();c++) {
            Set<Integer> unique=new HashSet<>();for(int lit:f.clauses.get(c))unique.add(Math.abs(lit)-1);
            for(int i:unique)occurrence.get(i).add(c);
        }
        boolean[] seen=new boolean[f.n];boolean[] first={false};long[] advice={0};
        Indomain<IntVar> value=var->{
            int i=index.get(var);
            if(mode.equals("positive"))return var.max();
            if(mode.equals("repair")) {
                int a=0,b=0;
                for(int c:occurrence.get(i)) {
                    boolean other=false,pos=false,neg=false;
                    for(int lit:f.clauses.get(c)) {
                        int j=Math.abs(lit)-1;
                        if(j==i){if(lit>0)pos=true;else neg=true;continue;}
                        int v=x[j].singleton()?x[j].value():(hints[j]>0?1:0);
                        if((v==1)==(lit>0)){other=true;break;}
                    }
                    if(!other){if(pos)b++;if(neg)a++;}
                }
                advice[0]++;return b>a?1:a>b?0:hints[i]>0?1:0;
            }
            boolean use=mode.equals("model_all") || (mode.equals("model_once")&&!seen[i]) ||
                         (mode.equals("model_first")&&!first[0]);
            seen[i]=true;first[0]=true;
            if(use){advice[0]++;return hints[i]>0?1:0;}
            return var.min();
        };
        DepthFirstSearch<IntVar> search=new DepthFirstSearch<>();
        search.setPrintInfo(false);search.setTimeOutMilliseconds((long)(seconds*1000));
        long searchStart=System.nanoTime();
        boolean sat=!empty && search.labeling(store,new SimpleSelect<>(x,new WeightedDegree<>(store),value));
        long end=System.nanoTime();
        if(sat)for(int[] clause:f.clauses) {
            boolean ok=false;for(int lit:clause)if((x[Math.abs(lit)-1].value()==1)==(lit>0)){ok=true;break;}
            if(!ok)throw new IllegalStateException("Invalid SAT assignment");
        }
        String status=sat?"SAT":search.timeOutOccured?"TIMEOUT":"UNSAT";
        return String.format(Locale.ROOT,
            "{\"id\":%s,\"engine\":\"JaCoP\",\"variant\":\"%s\",\"status\":\"%s\",\"work_ms\":%.6f,\"search_ms\":%.6f,\"nodes\":%d,\"decisions\":%d,\"backtracks\":%d,\"failures\":%d,\"advice_queries\":%d}",
            id,mode,status,(end-start)/1e6,(end-searchStart)/1e6,search.getNodes(),search.getDecisions(),
            search.getBacktracks(),search.getWrongDecisions(),advice[0]);
    }
    public static void main(String[] args) throws Exception {
        ChocoSatGuidance.Formula warm=new ChocoSatGuidance.Formula();warm.n=2;warm.clauses.add(new int[]{1,2});
        for(int i=0;i<8;i++)solve("0",warm,new int[]{1,-1},"repair",1.);
        System.out.println("READY");System.out.flush();
        BufferedReader input=new BufferedReader(new InputStreamReader(System.in));String line;
        while((line=input.readLine())!=null) {
            if(line.equals("QUIT"))break;
            String[] a=line.split("\t");
            int[] phases=Arrays.stream(a[2].split(",")).mapToInt(Integer::parseInt).toArray();
            ChocoSatGuidance.Formula f=ChocoSatGuidance.read(a[1]);
            if(phases.length!=f.n)throw new IllegalArgumentException("Phase length mismatch");
            System.out.println(solve(a[0],f,phases,a[3],Double.parseDouble(a[5])));System.out.flush();
        }
    }
}
