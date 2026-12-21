import torch, torch.nn.functional as F
torch.manual_seed(0); torch.set_default_dtype(torch.float64)
T,d,dv,g=16,4,3,0.9
q,k,v=torch.randn(T,d),torch.randn(T,d),torch.randn(T,dv)
phi=lambda z:F.elu(z)+1
i=torch.arange(T)
D=torch.where(i[:,None]>=i[None,:], g**(i[:,None]-i[None,:]).double(), torch.zeros(()))
A=(phi(q)@phi(k).t())*D
par=(A@v)/A.sum(1,keepdim=True)
S=torch.zeros(d,dv); z=torch.zeros(d); out=[]
for t in range(T):
    S=g*S+torch.outer(phi(k[t]),v[t]); z=g*z+phi(k[t]); out.append(phi(q[t])@S/(phi(q[t])@z))
print((par-torch.stack(out)).abs().max().item())
