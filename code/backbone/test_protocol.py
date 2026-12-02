import unittest
import numpy as np
import torch
from common import *
from models import TeRDy,TCompoundE
from regularizers import N3,Lambda3

class ProtocolTests(unittest.TestCase):
    def test_filter_sources(self):
        tr=np.array([[0,0,1,0]]);va=np.array([[0,0,2,0]]);te=np.array([[0,0,3,0]])
        val=filters([tr,va],1);test=filters([tr,va,te],1)
        self.assertNotIn(3,val['rhs'][(0,0,0)]);self.assertIn(3,test['rhs'][(0,0,0)])
        self.assertEqual(val['lhs'][(2,1,0)],[0])
    def test_ties_target_and_nonmutation(self):
        s=torch.tensor([[1.,1.,2.,0.],[1.,1.,2.,0.]])
        orig=s.clone();r=rank_scores(s,torch.tensor([0,0]),[[0,2],[2]])
        self.assertEqual(r.tolist(),[1,1]);self.assertTrue(torch.equal(s,orig))
    def test_group_split(self):
        n=101;idx=np.random.default_rng(7).permutation(n);a=np.r_[idx[:50],idx[:50]+n];b=np.r_[idx[50:],idx[50:]+n]
        self.assertFalse(set(a%n)&set(b%n));self.assertEqual(len(a)+len(b),2*n)
    def test_zero_regularizer_gradients(self):
        x=torch.zeros(3,8,requires_grad=True)
        loss=Lambda3(.1)(x);loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for cls in [TeRDy,TCompoundE]:
            m=cls((150,4,150,10),16)
            with torch.no_grad():
                for p in m.parameters():p.zero_()
            _,f,t,*_=m(torch.tensor([[0,0,1,0]]))
            v=N3(.1)(f)+Lambda3(.1)(t);v.backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad.coalesce().values() if p.grad.is_sparse else p.grad).all() for p in m.parameters()))
    def test_seeding_and_train_score_consistency(self):
        for cls in [TeRDy,TCompoundE]:
            seed_all(7);m=cls((150,4,150,10),16);seed_all(7);other=cls((150,4,150,10),16)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(m.parameters(),other.parameters())))
            q=torch.tensor([[0,0,1,0],[2,1,3,1]])
            pred,factors,tv,*extra=m(q)
            self.assertTrue(torch.allclose(pred,m.get_queries(q)@m.get_rhs(0,150),atol=1e-6))
            loss=torch.nn.functional.cross_entropy(pred,q[:,2])+N3(.001)(factors)+Lambda3(.001)(tv)
            if extra:loss=loss+.001*extra[0]
            opt=torch.optim.Adagrad(m.parameters(),lr=.01);loss.backward();opt.step()
            self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))

if __name__=='__main__':unittest.main()
