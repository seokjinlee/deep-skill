"""Local neural operators. No evaluation labels or arithmetic functions here."""
import itertools
import torch
from torch import nn
from .delta import DeltaBlock

class Compact(nn.Module):
    """One symmetric table and one set of weights per operator, shared across arities."""
    def __init__(self, base):
        super().__init__()
        x,y=torch.triu_indices(10,10)
        pair=torch.empty(10,10,dtype=torch.long)
        pair[x,y]=pair[y,x]=torch.arange(55)
        self.register_buffer('pair',pair)
        self.table=nn.Parameter(((base+base.transpose(1,2))*.5)[:,x,y])
        self.gates=nn.Parameter(torch.zeros(4,6))
        # A rank fraction q chooses its two bracketing sample ranks.
        for n in range(3,11):
            i=torch.arange(5)*(n-1)
            self.register_buffer('choices'+str(n),torch.stack((i//4,(i+3)//4),0))
    def law(self):
        return self.table.softmax(-1)[:,self.pair]
    def forward(self,op,x,ranks):
        a=self.law()
        z=a[op,x[:,0],x[:,1]]
        for j in range(2,x.shape[1]):
            z=(z[:,None]@a[op,x[:,j]]).squeeze(1)
        n=x.shape[1]
        if n==2 or ranks is None:return z
        ordered=x.gather(1,ranks[x].argsort(1))
        i,j=ordered[:,getattr(self,'choices'+str(n))].unbind(1)
        cand=torch.cat((z[:,None],a[op[:,None],i,j]),1)
        return (self.gates.softmax(-1)[op,None]@cand).squeeze(1)

class Legacy(nn.Module):
    """Earlier all-rank-pair family, one separate switch for each arity."""
    def __init__(self,base):
        super().__init__()
        self.table=nn.Parameter(base.clone())
        self.gates=nn.ParameterList()
        for n in range(3,6):
            p=torch.tensor(list(itertools.combinations_with_replacement(range(n),2))).T.contiguous()
            self.register_buffer('choices'+str(n),p)
            self.gates.append(nn.Parameter(torch.zeros(4,p.size(1)+1)))
    def law(self):
        return ((self.table+self.table.transpose(1,2))*.5).softmax(-1)
    def forward(self,op,x,ranks):
        a=self.law()
        z=a[op,x[:,0],x[:,1]]
        for j in range(2,x.shape[1]):z=(z[:,None]@a[op,x[:,j]]).squeeze(1)
        n=x.shape[1]
        if n==2:return z
        ordered=x.gather(1,ranks[x].argsort(1))
        i,j=ordered[:,getattr(self,'choices'+str(n))].unbind(1)
        cand=torch.cat((z[:,None],a[op[:,None],i,j]),1)
        return (self.gates[n-3].softmax(-1)[op,None]@cand).squeeze(1)

class Tree(nn.Module):
    def __init__(self):
        super().__init__()
        self.route=nn.Parameter(.1*torch.randn(2,2))
        self.table=nn.Parameter(.15*torch.randn(4,10,10,10)+.7*torch.eye(10))
        self.register_buffer('I',torch.eye(10))
    def forward(self,op,x,ranks):
        z=self.I[x[:,0]]
        r=self.route.softmax(-1)
        a=self.table.softmax(-1).reshape(4,100,10)[op]
        for tok in x.T[1:]:
            u,v=(r@torch.stack((z,self.I[tok]),1)).unbind(1)
            z=((v[:,:,None]*u[:,None,:]).flatten(1)[:,None]@a).squeeze(1)
        return z

class Sequence(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.emb=nn.Embedding(40,16)
        self.f=nn.GRU(16,24,batch_first=True) if kind=='gru' else DeltaBlock(16,2,2)
        self.head=nn.Linear(24 if kind=='gru' else 16,10)
    def forward(self,op,x,ranks):
        u=x.gather(1,ranks[x].argsort(1))
        h=self.f(self.emb(op[:,None]*10+u))
        return self.head((h[0] if self.kind=='gru' else h)[:,-1]).softmax(1)

def make(name,seed):
    torch.manual_seed(seed)
    if name in ('gru','delta2'):return Sequence(name)
    if name=='tree':return Tree()
    base=.15*torch.randn(4,10,10,10)
    return Legacy(base) if name.startswith('legacy') else Compact(base)
