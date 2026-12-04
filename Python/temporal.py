"""Causal tapped-delay and multiscale RMS features; no external DSP dependency."""
import numpy as np

DEFAULT_LAGS=(0,1,2,4,8,16,32,64)
DEFAULT_TIMES_MS=(1.,10.,50.,200.,500.)

class TemporalFeatures:
    def __init__(self, sample_rate, channels, lags=DEFAULT_LAGS, times_ms=DEFAULT_TIMES_MS):
        if sample_rate<=0 or channels not in (1,2):
            raise ValueError("Invalid rate or channels")
        self.lags=tuple(lags)
        self.times_ms=tuple(times_ms)
        if not self.lags or self.lags[0]!=0 or any(not isinstance(k,int) or k<0 for k in self.lags) or tuple(sorted(set(self.lags)))!=self.lags:
            raise ValueError("Lags must be unique ascending nonnegative integers starting at zero")
        if not self.times_ms or any(not np.isfinite(t) or t<=0 for t in self.times_ms):
            raise ValueError("Invalid envelope time constants")
        self.channels=channels
        self.alpha=np.exp(-1000/(sample_rate*np.asarray(self.times_ms,dtype=float)))
        self.reset()

    def reset(self):
        self.history=np.zeros((max(self.lags),self.channels),dtype=np.float64)
        self.power=np.zeros((len(self.times_ms),self.channels),dtype=np.float64)

    def process(self,x):
        x=np.asarray(x,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=self.channels or not np.isfinite(x).all():
            raise ValueError("Invalid audio")
        n=len(x)
        result=np.empty((n,self.channels*(len(self.lags)+len(self.times_ms))),dtype=np.float32)
        if not n: return result
        h=len(self.history)
        joined=np.concatenate((self.history,x))
        for j,k in enumerate(self.lags):
            result[:,j*self.channels:(j+1)*self.channels]=joined[h-k:h-k+n]
        if h: self.history=joined[-h:].copy()
        square=x*x
        for j,a in enumerate(self.alpha):
            # Vectorized recurrence in short chunks; exponent bounded for numerical stability.
            offset=(len(self.lags)+j)*self.channels
            if a==0:
                result[:,offset:offset+self.channels]=np.abs(x)
                self.power[j]=square[-1]
                continue
            if a==1:
                result[:,offset:offset+self.channels]=np.sqrt(self.power[j])
                continue
            chunk=max(1,min(2048,int(24/-np.log(a))))
            for start in range(0,n,chunk):
                u=square[start:start+chunk]
                decay=a**np.arange(1,len(u)+1,dtype=np.float64)
                p=decay[:,None]*(self.power[j]+np.cumsum((1-a)*u/decay[:,None],axis=0))
                self.power[j]=p[-1]
                result[start:start+len(u),offset:offset+self.channels]=np.sqrt(np.maximum(p,0))
        return result

def transform(x,sample_rate,lags=DEFAULT_LAGS,times_ms=DEFAULT_TIMES_MS):
    return TemporalFeatures(sample_rate,x.shape[1],lags,times_ms).process(x)
