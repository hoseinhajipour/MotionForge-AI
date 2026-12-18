"""Conditional neural motion field. Runtime uses NumPy and SciPy only."""
from functools import lru_cache
import json
import re
from collections import Counter
import numpy as np
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d

BASE=("idle","walk","backward","left","right","crouch","run","jump")
GEST=("none","wave","salute","cheer","clap","both")
HOLD=(("walk","wave"),("backward","salute"),("left","cheer"))
LIBRARY_SCHEMA="motionforge.gen5-library.1"
_MOTION_ACTIONS={"walk","run","jump","turn","idle","stand","sit","kneel","crouch","crawl","climb","swim",
                 "dance","wave","clap","salute","punch","kick","hit","attack","block","fight","aim","shoot",
                 "reload","throw","dodge","fall","roll","reach","grab","hold","carry","push","pull","open",
                 "close","drink","eat","bite","talk","point","shake","smile","laugh","cry","spin","sprint"}


def library_phase_features(phase,cyclic):
    phase=np.asarray(phase,dtype=np.float32)
    # A circular first coordinate gives loops identical features at both ends;
    # one-shot actions retain a linear coordinate so their start and end differ.
    first=.5-.5*np.cos(2*np.pi*phase) if cyclic else phase
    angles=phase[:,None]*np.arange(1,9,dtype=np.float32)*2*np.pi
    return np.column_stack((first,np.sin(angles),np.cos(angles))).astype("f")

def features(base,gesture,p,q):
    # Per-word harmonic coordinates plus joint rhythm features.
    def encode(vocab,key,t):
        angles=t[:,None]*np.arange(1,9)*2*np.pi
        z=np.column_stack((np.ones(len(t))*2,np.sin(angles),np.cos(angles)))
        gate=np.eye(len(vocab))[vocab.index(key)]
        return (z[:,:,None]*gate).reshape(len(t),-1)
    return np.column_stack((encode(BASE,base,p),encode(GEST,gesture,q),
                            np.sin(2*np.pi*p)*np.sin(2*np.pi*q))).astype("f")


def parse(prompt):
    s=prompt.casefold().replace("ي","ی").replace("ك","ک").replace("\u200c"," ")
    def has(pattern):
        return bool(re.search(pattern,s))
    a="idle"
    if has(r"jump|پرش|بپر"): a="jump"
    elif has(r"crouch|خمیده|نشسته"): a="crouch"
    elif has(r"backward|backwards|عقب"): a="backward"
    elif has(r"run|jog|بدو|دویدن"): a="run"
    elif has(r"walk|step|راه|قدم|برو"):
        a="left" if has("left|چپ") else "right" if has("right|راست") else "walk"
    g="none"
    if has("salut|سلام نظامی"): g="salute"
    elif has("cheer|جشن|خوشحالی"): g="cheer"
    elif has("clap|کف بزن|دست بزن"): g="clap"
    elif has("wav|تکان|سلام"):
        g="both" if has("both|two hands|دو دست") else "wave"
    mood_only=has(r"\b(?:angry|angrily|anger|furious|furiously|enraged|irate|raging|happy|happiness|joyful|joy|sad|sadness|unhappy|laughing|laughter|crying|fearful|fear|scared|afraid|surprised|surprise|shocked|confused|confusion|disgusted|disgust|embarrassed|suspicious|excited|excitement|pain|hurt|sleepy|drowsy|tired)\b|عصبانی|خشمگین|خشم|خوشحال|شاد|غمگین|ناراحت|خندان|قهقهه|گریه|گریان|ترسیده|وحشت|متعجب|شگفت|گیج|سردرگم|منزجر|چندش|خجالت|مشکوک|هیجان|درد|خسته|خواب")
    unsupported=has(r"\b(?:dance|dancing|moonwalk|cartwheel|somersault|flip|crawl|climb|swim|sneak|dodge|fight|punch|kick|push|pull|roll|fall|throw|catch|spin|bow|backpedal|sprint|limp|skate|sit|kneel|lie|flee)\b|رقص|رقصیدن|مشت|لگد|سقوط|غلت|شنا|خزیدن|نشستن|زانو")
    if unsupported:
        raise ValueError("This action needs a matching trained motion in the Gen 5 library.")
    if a=="idle" and g=="none" and not has("idle|stand|ایستاده|بایست") and not mood_only:
        raise ValueError("Unsupported Gen 5 intent. Try walk while waving, or choose Gen 4.")
    pace=.75 if has("slow|آهسته|آرام") else 1.24 if has("fast|quick|سریع|تند") else 1.
    return a,g,pace


class Gen5:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f["schema"])!="motionforge.gen5.1": raise ValueError("Invalid Gen 5 weights")
            self.net={k:f[k].astype("f") for k in ("mu","sd","periods","travel","0.weight","0.bias","2.weight","2.bias","4.weight","4.bias")}

    def generate(self,prompt,duration=4,fps=30,seed=0,loop=False):
        if not 0<duration<=60 or not 1<=fps<=120: raise ValueError("Invalid duration or frame rate")
        a,g,pace=parse(prompt)
        rng=np.random.default_rng(seed)
        n=max(1,round(duration*fps))
        t=np.arange(n)/fps
        w=self.net
        def phase(period,cyclic,rate):
            v=t*rate/period
            if loop and cyclic and n>1:
                return np.linspace(0,max(1,round(v[-1])),n)
            return v if cyclic else np.minimum(v,.996)
        gait=a not in ("idle","jump")
        p=phase(w["periods"][BASE.index(a)],gait,pace)
        q=phase(w["periods"][len(BASE)+GEST.index(g)-1],g in ("wave","clap"),pace*rng.uniform(.94,1.06)) if g!="none" else np.zeros(n)
        x=features(a,g,p,q)
        for k in ("0","2","4"):
            x=x@w[k+".weight"].T+w[k+".bias"]
            if k!="4": x*=expit(x)
        output=gaussian_filter1d(x*w["sd"]+w["mu"],max(.45,.024*fps),axis=0,mode="nearest")
        body=output[:,:165].reshape(n,55,3)
        root=output[:,165:]/5
        root-=root[:1].copy()
        root+=p[:,None]*w["travel"][BASE.index(a)]
        if loop and n>1:
            k=min(n,max(2,round(fps*.16)))
            body[-k:]+=np.linspace(0,1,k)[:,None,None]*(body[0]-body[-1])
        return (body+np.pi)%(2*np.pi)-np.pi,root,dict(actions=[a+" + "+g if g!="none" else a],starts=[0],gait=gait)


def _motion_tokens(value):
    text=str(value).casefold().replace("ي","ی").replace("ك","ک").replace("ـ","")
    text=text.replace("\u200c"," ").replace("&"," and ")
    text=re.sub(r"\bhip[\s-]+hop\b","hiphop",text)
    tokens=re.findall(r"[a-z0-9]+|[\u0600-\u06ff]+",text)
    aliases={
        "walking":"walk","walks":"walk","walked":"walk","running":"run","runs":"run","ran":"run",
        "jogging":"run","jogged":"run","jogs":"run","sprinting":"run","sprints":"run","sprinted":"run",
        "dancing":"dance","dances":"dance","danced":"dance","jumping":"jump","jumps":"jump","jumped":"jump",
        "leaping":"jump","leaps":"jump","hopping":"jump","hops":"jump","waving":"wave","waves":"wave",
        "clapping":"clap","claps":"clap","punching":"punch","punches":"punch","kicking":"kick","kicks":"kick",
        "cartwheeling":"cartwheel","spinning":"spin","spins":"spin","saluting":"salute","salutes":"salute",
        "backwards":"backward","reverse":"backward","reversing":"backward","fwd":"forward","bwd":"backward",
        "leftward":"left","rightward":"right","turning":"turn","turns":"turn","rotating":"turn","rotates":"turn",
        "pivoting":"turn","pivots":"turn","aiming":"aim","aims":"aim","targeting":"aim","targets":"aim",
        "shooting":"shoot","fires":"shoot","firing":"shoot","shot":"shoot","reloading":"reload","reloads":"reload",
        "dodging":"dodge","dodges":"dodge","evading":"dodge","evasion":"dodge","blocking":"block","blocks":"block",
        "defending":"block","guarding":"block","attacking":"attack","attacks":"attack","striking":"hit","struck":"hit",
        "hitting":"hit","hits":"hit","impact":"hit","falling":"fall","falls":"fall","fell":"fall",
        "stumbling":"fall","stumbles":"fall","throwing":"throw","throws":"throw","grabbing":"grab","grabs":"grab",
        "climbing":"climb","climbs":"climb","crawling":"crawl","crawls":"crawl","swimming":"swim","swims":"swim",
        "kneeling":"kneel","kneels":"kneel","crouching":"crouch","crouches":"crouch","squatting":"crouch",
        "sitting":"sit","sits":"sit","seated":"sit","standing":"stand","stands":"stand","stood":"stand",
        "lying":"lie","lies":"lie","laying":"lie","pushing":"push","pushes":"push","pulling":"pull","pulls":"pull",
        "opening":"open","opens":"open","closing":"close","closes":"close","picking":"pick","picks":"pick",
        "lifting":"lift","lifts":"lift","carrying":"carry","carries":"carry","placing":"place","places":"place",
        "drinking":"drink","drinks":"drink","drank":"drink","walking":"walk","idle":"idle","waiting":"idle",
        "wait":"idle","resting":"idle","rest":"idle","fast":"fast","quickly":"fast","quick":"fast",
        "rapidly":"fast","slowly":"slow","slower":"slow","gently":"gentle","aggressively":"aggressive",
        "angrily":"angry","anger":"angry","furiously":"angry","furious":"angry","enraged":"angry","irate":"angry",
        "happily":"happy","happiness":"happy","joy":"happy","joyful":"happy","cheerful":"happy",
        "sadly":"sad","sadness":"sad","unhappy":"sad","sorrowful":"sad","fearfully":"fearful","scared":"fearful",
        "afraid":"fearful","surprise":"surprised","shocked":"surprised","astonished":"surprised","excited":"excited",
        "excitement":"excited","laughing":"laugh","laughs":"laugh","laughter":"laugh","crying":"cry","cries":"cry",
        "hiphop":"dance","normally":"normal","usual":"normal","regularly":"normal",
        "woman":"female","women":"female","female":"female","man":"male","men":"male","male":"male",
        "firearm":"weapon","firearms":"weapon","handgun":"pistol","sidearm":"pistol",
        "دویدن":"run","دوید":"run","دویدند":"run","راه":"walk","رفتن":"walk","برو":"walk","بروید":"walk",
        "قدم":"walk","پرش":"jump","پریدن":"jump","بپر":"jump","رقص":"dance","رقصیدن":"dance",
        "شنا":"swim","مشت":"punch","لگد":"kick","چرخ":"turn","چرخش":"turn","نشستن":"sit","بنشین":"sit",
        "ایستادن":"stand","بایست":"stand","افتادن":"fall","سقوط":"fall","خزیدن":"crawl","زانو":"kneel",
        "دفاع":"block","حمله":"attack","ضربه":"hit","شلیک":"shoot","نشانه":"aim","گرفتن":"grab",
        "پرتاب":"throw","هل":"push","کشیدن":"pull","باز":"open","بستن":"close","عصبانی":"angry",
        "خشمگین":"angry","خشم":"angry","خوشحال":"happy","شاد":"happy","غمگین":"sad","ناراحت":"sad",
        "ترسیده":"fearful","متعجب":"surprised","هیجان":"excited","خندان":"laugh","گریه":"cry",
    }
    stop={
        "a","an","the","and","or","to","for","of","in","on","with","while","please","make","do","does",
        "did","perform","create","generate","animate","animation","animations","motion","movement","clip","sequence",
        "move","character","person","model","someone","he","she","they","it","this","that","again","loop","looping",
        "into","onto","from","by","as","at","after","before","then","can","could","would","should","me","you",
        "your","is","are","was","were","be","been","being","show","showing","use","using","now","a","an",
        "بزن","کن","بده","برو","انجام","حرکت","شخصیت","کاراکتر","لطفا","لطفاً","با","به","در","و","را","از",
    }
    return [aliases.get(token,token) for token in tokens if token not in stop]


class Gen5Library:
    """Small phase-conditioned neural adapter distilled from canonical FBX clips."""
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f["schema"])!=LIBRARY_SCHEMA: raise ValueError("Invalid Gen 5 motion-library weights")
            self.signature=str(f["signature"])
            self.labels=f["labels"].astype(str).tolist()
            self.source_names=f["source_names"].astype(str).tolist()
            self.descriptions=f["descriptions"].astype(str).tolist() if "descriptions" in f else [""]*len(self.labels)
            self.search_texts=f["search_texts"].astype(str).tolist() if "search_texts" in f else [
                " ".join((label,description,source)) for label,description,source in zip(self.labels,self.descriptions,self.source_names)
            ]
            self.dataset_ids=f["dataset_ids"].astype(str).tolist()
            self.durations=f["durations"].astype("f")
            self.fps=f["source_fps"].astype("f")
            self.cyclic=f["cyclic"].astype(bool)
            self.travel=f["travel"].astype("f")
            self.net={k:f[k].astype("f") for k in (
                "embedding", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias",
                "fc3.weight", "fc3.bias", "mu", "sd",
            )}
            self.metrics={"angle_mae":float(f["angle_mae"]),"root_mae":float(f["root_mae"]),
                          "device":str(f["device"]),"skipped":int(f["skipped_count"]) if "skipped_count" in f else 0}
            self.skipped_examples=json.loads(str(f["skipped_examples"])) if "skipped_examples" in f else []
        self.trained_clips=len(self.labels)
        count=len(self.labels)
        if not count or any(len(x)!=count for x in (self.source_names,self.descriptions,self.search_texts,self.dataset_ids,self.durations,self.fps,self.cyclic)):
            raise ValueError("Incomplete Gen 5 motion-library metadata")
        self.label_tokens=[set(_motion_tokens(label)) for label in self.labels]
        self.search_tokens=[set(_motion_tokens(text)) for text in self.search_texts]
        frequency=Counter(token for candidate in self.search_tokens for token in candidate)
        self.token_weights={token:1.0+np.log((count+1)/(frequency.get(token,0)+1)) for token in frequency}

    def select(self,prompt,seed=0):
        query=set(_motion_tokens(prompt))
        if not query: return None
        query_weight={token:self.token_weights.get(token,1.0) for token in query}
        query_total=sum(query_weight.values()) or 1.0
        conflicts={"left":"right","right":"left","forward":"backward","backward":"forward",
                   "fast":"slow","slow":"fast"}
        opposite={conflicts[token] for token in query if token in conflicts}-query
        scores=[]
        normalized_query=" ".join(_motion_tokens(prompt))
        query_actions=query & _MOTION_ACTIONS
        for index,(label,candidate,title) in enumerate(zip(self.labels,self.search_tokens,self.label_tokens)):
            if not candidate or not opposite.isdisjoint(candidate): continue
            shared=query & candidate
            if not shared: continue
            if len(query_actions)>1 and not query_actions.issubset(candidate & _MOTION_ACTIONS): continue
            shared_weight=sum(query_weight[token] for token in shared)
            coverage=shared_weight/query_total
            title_shared=query & title
            title_weight=sum(query_weight[token] for token in title_shared)
            title_precision=len(title_shared)/max(1,len(title))
            score=.72*coverage+.18*(title_weight/query_total)+.10*title_precision
            normalized_title=" ".join(_motion_tokens(label))
            if normalized_query==normalized_title:
                score=1.0
            if coverage>=.54 and score>=.55:
                scores.append((score,coverage,index))
        if not scores: return None
        best=max(score for score,_,_ in scores)
        best_coverage=max(coverage for score,coverage,_ in scores if score>=best-.025)
        choices=[index for score,coverage,index in scores if score>=best-.025 and coverage>=best_coverage-.03]
        return int(choices[np.random.default_rng(seed).integers(len(choices))])

    def generate(self,prompt,duration=4,fps=30,seed=0,loop=False,speed=1.0):
        if not 0<duration<=60 or not 1<=fps<=120: raise ValueError("Invalid duration or frame rate")
        index=self.select(prompt,seed)
        if index is None: raise ValueError("No trained Gen 5 motion matches this prompt. Add a labeled FBX and retrain the motion library.")
        n=max(1,round(duration*fps))
        source_duration=max(float(self.durations[index]),1/max(float(self.fps[index]),1.0))
        text=str(prompt).casefold()
        pace=.75 if re.search(r"slow|آهسته|آرام",text) else 1.24 if re.search(r"fast|quick|سریع|تند",text) else 1.0
        t=np.arange(n,dtype=np.float32)/fps*pace
        if self.cyclic[index]:
            cycle_position=t/source_duration
            if loop and n>1:
                cycle_position=np.linspace(0,max(1,round(float(cycle_position[-1]))),n,dtype=np.float32)
            cycles=np.floor(cycle_position).astype(np.float32)
            phase=cycle_position%1.0
        else:
            cycles=np.zeros(n,np.float32)
            phase=np.minimum(t/source_duration,1.0)
        w=self.net
        x=np.column_stack((np.broadcast_to(w["embedding"][index],(n,w["embedding"].shape[1])),
                           library_phase_features(phase,bool(self.cyclic[index]))))
        for layer in ("fc1","fc2","fc3"):
            x=x@w[layer+".weight"].T+w[layer+".bias"]
            if layer!="fc3": x=x/(1+np.exp(-np.clip(x,-30,30)))
        output=x*w["sd"]+w["mu"]
        from scipy.ndimage import gaussian_filter1d
        output=gaussian_filter1d(output,max(.45,.018*fps),axis=0,mode="nearest")
        body=output[:,:165].reshape(n,55,3)
        body=(body+np.pi)%(2*np.pi)-np.pi
        root=output[:,165:]+cycles[:,None]*self.travel[index]
        root-=root[:1].copy()
        normalized_label=" ".join(_motion_tokens(self.labels[index]))
        gait=any(token in normalized_label.split() for token in ("walk","run","jog","sprint","stride"))
        return body,root,dict(actions=[self.labels[index]],starts=[0],gait=gait,
                              library_motion=True,source_dataset_id=self.dataset_ids[index])


@lru_cache(maxsize=1)
def load(path,stamp):
    return Gen5(path)


@lru_cache(maxsize=1)
def load_library(path,stamp):
    return Gen5Library(path)
