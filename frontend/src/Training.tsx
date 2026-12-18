import {useEffect,useRef,useState,useMemo} from "react";
import {Cpu, FilePlus2, Database, RefreshCw, Search, Trash2, ArrowUpRight, CloudDownload, Video, FolderOpen} from "lucide-react";
const API="http://127.0.0.1:8010/api";
type MotionDataset = {
  id: string;
  source_name: string;
  label: string;
  description: string;
  frame_count: number;
  source_fps: number;
  created_at: string;
};

type MotionCaptureJob = {
  id: string;
  filename: string;
  label: string;
  description: string;
  source_fps: number;
  status: string;
  progress: number;
  message: string;
  dataset_ids: string[];
  frame_count: number | null;
  device: string | null;
  created_at: string;
  updated_at: string;
};

type MixamoClip = {
  filename: string;
  label: string;
  frames: number;
  downloaded: boolean;
};

type TrainingStatus = {
  gen5?: {ready:boolean;library?:{ready:boolean;training:string;progress:number;message:string;clips?:number;stale?:boolean;metrics?:{angle_mae:number;root_mae:number;device:string;skipped?:number};skipped_examples?:{label:string;error:string}[]}};
  gen4?: {ready:boolean};
  gen3?: {can_train:boolean;ready:boolean;epoch?:number};
  gen2?: { ready:boolean; can_train:boolean; train?:number; validation?:number; epoch?:number;
    error?:string; metrics?:{test_count:number;mean_angle_deg:number;root_error_m:number} };
  status: string;
  progress: number;
  message: string;
  dataset_count: number;
  model_ready: boolean;
  provider: string;
  blender_available: boolean;
  training_device: string;
};


export function useTraining(setStatus:(s:string)=>void,setStatusKind:(s:"info"|"success"|"error")=>void) {
  const [trainingStatus, setTrainingStatus] = useState<TrainingStatus | null>(null);
  const [motionDatasets, setMotionDatasets] = useState<MotionDataset[]>([]);
  const [motionDatasetSearch, setMotionDatasetSearch] = useState("");
  const [trainingFile, setTrainingFile] = useState<File | null>(null);
  const [trainingLabel, setTrainingLabel] = useState("");
  const [trainingFolderFiles, setTrainingFolderFiles] = useState<File[]>([]);
  const [rigProfile, setRigProfile] = useState<"auto"|"mixamo"|"unity"|"unreal">("auto");
  const [isUploadingTrainingData, setIsUploadingTrainingData] = useState(false);
  const [isUploadingFolder, setIsUploadingFolder] = useState(false);
  const [isStartingTraining, setIsStartingTraining] = useState(false);
  const [isStartingGen5Training, setIsStartingGen5Training] = useState(false);
  const [mixamoSearch, setMixamoSearch] = useState("");
  const [mixamoClips, setMixamoClips] = useState<MixamoClip[]>([]);
  const [mixamoCatalogLoaded, setMixamoCatalogLoaded] = useState(false);
  const [isLoadingMixamo, setIsLoadingMixamo] = useState(false);
  const [mixamoBusyFilename, setMixamoBusyFilename] = useState<string | null>(null);
  const [mocapJobs, setMocapJobs] = useState<MotionCaptureJob[]>([]);
  const [mocapPoseModelAvailable, setMocapPoseModelAvailable] = useState(true);
  const [mocapMaxVideoBytes, setMocapMaxVideoBytes] = useState(500*1024*1024);
  const [mocapFile, setMocapFile] = useState<File | null>(null);
  const [mocapLabel, setMocapLabel] = useState("");
  const [mocapDescription, setMocapDescription] = useState("");
  const [mocapFps, setMocapFps] = useState(30);
  const [isUploadingMocap, setIsUploadingMocap] = useState(false);
  const [mocapBusyJobId, setMocapBusyJobId] = useState<string | null>(null);
  const trainingFileInput = useRef<HTMLInputElement>(null);
  const trainingFolderInput = useRef<HTMLInputElement>(null);
  const mocapFileInput = useRef<HTMLInputElement>(null);

  async function refreshTraining() {
    const [statusResponse, datasetsResponse, mocapResponse] = await Promise.all([
      fetch(`${API}/training/status`),
      fetch(`${API}/training/datasets`),
      fetch(`${API}/training/mocap/jobs`),
    ]);
    if (!statusResponse.ok || !datasetsResponse.ok) {
      throw new Error("Could not load local training status.");
    }
    const [statusData, datasetData] = await Promise.all([statusResponse.json(), datasetsResponse.json()]);
    setTrainingStatus(statusData as TrainingStatus);
    setMotionDatasets(datasetData.datasets as MotionDataset[]);
    if (mocapResponse.ok) {
      const mocapData = await mocapResponse.json();
      setMocapJobs(mocapData.jobs as MotionCaptureJob[]);
      setMocapPoseModelAvailable(Boolean(mocapData.pose_model_available));
      if (typeof mocapData.max_video_bytes === "number") setMocapMaxVideoBytes(mocapData.max_video_bytes);
    }
    return statusData as TrainingStatus;
  }

  async function addTrainingFile() {
    if (!trainingFile) {
      setStatus("Select a Mixamo FBX animation first.");
      setStatusKind("error");
      return;
    }
    const label = trainingLabel.trim() || trainingFile.name.replace(/\.fbx$/i, "").replace(/[_-]+/g, " ");
    const form = new FormData();
    form.append("file", trainingFile);
    form.append("label", label);
    form.append("rig_profile", rigProfile);
    setIsUploadingTrainingData(true);
    setStatus("Importing FBX into the local motion dataset...");
    setStatusKind("info");
    try {
      const response = await fetch(`${API}/training/datasets`, { method: "POST", body: form });
      if (!response.ok) throw new Error(`FBX import failed (${response.status}): ${await response.text()}`);
      const result = await response.json();
      await refreshTraining();
      setTrainingFile(null);
      setTrainingLabel("");
      if (trainingFileInput.current) trainingFileInput.current.value = "";
      setStatus(result.message ?? "FBX motion added to the local dataset.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Could not import the FBX animation.");
      setStatusKind("error");
    } finally {
      setIsUploadingTrainingData(false);
    }
  }

  async function addTrainingFolder() {
    const files = trainingFolderFiles.filter((file) => file.name.toLowerCase().endsWith(".fbx"));
    if (!files.length) {
      setStatus("Choose a folder containing FBX animations.");
      setStatusKind("error");
      return;
    }
    setIsUploadingFolder(true);
    let imported = 0;
    let failed = 0;
    let firstFailure = "";
    try {
      const maxBatchBytes = 1.8 * 1024 * 1024 * 1024;
      let offset = 0;
      while (offset < files.length) {
        let end = offset;
        let batchBytes = 0;
        while (end < files.length && end - offset < 20 &&
          (end === offset || batchBytes + files[end].size <= maxBatchBytes)) {
          batchBytes += files[end].size;
          end += 1;
        }
        const batch = files.slice(offset, end);
        const form = new FormData();
        form.append("rig_profile", rigProfile);
        form.append("relative_paths", JSON.stringify(batch.map((file) =>
          (file as File & {webkitRelativePath?:string}).webkitRelativePath || file.name)));
        batch.forEach((file) => form.append("files", file, file.name));
        setStatus(`Importing FBX folder · ${Math.min(offset + batch.length, files.length)} of ${files.length} files…`);
        setStatusKind("info");
        const response = await fetch(`${API}/training/datasets/batch`, { method: "POST", body: form });
        if (!response.ok) throw new Error(`FBX folder import failed (${response.status}): ${await response.text()}`);
        const result = await response.json() as {datasets:MotionDataset[];failed:{file:string;error:string}[];message:string};
        imported += result.datasets.length;
        failed += result.failed.length;
        if (!firstFailure && result.failed.length) firstFailure = `${result.failed[0].file}: ${result.failed[0].error}`;
        offset = end;
      }
      await refreshTraining();
      setTrainingFolderFiles([]);
      if (trainingFolderInput.current) trainingFolderInput.current.value = "";
      setStatus(`Imported ${imported} motion clip(s) from the selected folder${failed ? ` · ${failed} file(s) failed · ${firstFailure}` : ""}.`);
      setStatusKind(failed ? "info" : "success");
    } catch (error) {
      await refreshTraining().catch(() => {});
      setStatus(error instanceof Error ? error.message : "Could not import the FBX folder.");
      setStatusKind("error");
    } finally {
      setIsUploadingFolder(false);
    }
  }

  async function searchMixamoCatalog() {
    setIsLoadingMixamo(true);
    try {
      const params = new URLSearchParams({ query: mixamoSearch.trim(), limit: "30" });
      const response = await fetch(`${API}/training/mixamo/catalog?${params}`);
      if (!response.ok) throw new Error(`Mixamo catalog failed (${response.status}): ${await response.text()}`);
      const result = await response.json();
      setMixamoClips(result.clips as MixamoClip[]);
      setMixamoCatalogLoaded(true);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Could not load the Mixamo catalog.");
      setStatusKind("error");
    } finally {
      setIsLoadingMixamo(false);
    }
  }

  async function useMixamoClip(clip: MixamoClip, importToTraining: boolean) {
    setMixamoBusyFilename(clip.filename);
    try {
      const endpoint = importToTraining ? "import" : "download";
      const response = await fetch(`${API}/training/mixamo/${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: clip.filename }),
      });
      if (!response.ok) throw new Error(`Mixamo ${endpoint} failed (${response.status}): ${await response.text()}`);
      const result = await response.json();
      setMixamoClips((previous) => previous.map((item) => item.filename === clip.filename
        ? { ...item, downloaded: true }
        : item));
      if (importToTraining) {
        await refreshTraining();
        setStatus(result.message ?? "Mixamo motion added to the local training dataset.");
      } else {
        setStatus(`Downloaded ${clip.filename} to the local Mixamo cache.`);
      }
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Could not use the Mixamo animation.");
      setStatusKind("error");
    } finally {
      setMixamoBusyFilename(null);
    }
  }

  async function startLocalTraining() {
    setIsStartingTraining(true);
    setStatus("Starting local model training...");
    setStatusKind("info");
    try {
      const response = await fetch(`${API}/training/model/train`, { method: "POST" });
      if (!response.ok) throw new Error(`Training could not start (${response.status}): ${await response.text()}`);
      const result = await response.json();
      await refreshTraining();
      setStatus(result.message ?? "Local model training started.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Local model training could not start.");
      setStatusKind("error");
    } finally {
      setIsStartingTraining(false);
    }
  }

  async function startGen5Training() {
    setIsStartingGen5Training(true);
    setStatus("Training the Gen 5 motion library from imported FBX clips…");
    setStatusKind("info");
    try {
      const response = await fetch(`${API}/training/gen5/train`, { method: "POST" });
      if (!response.ok) throw new Error(`Gen 5 training could not start (${response.status}): ${await response.text()}`);
      const result = await response.json();
      await refreshTraining();
      setStatus(result.message ?? "Gen 5 motion-library training started.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Gen 5 training could not start.");
      setStatusKind("error");
    } finally {
      setIsStartingGen5Training(false);
    }
  }

  async function removeTrainingDataset(dataset: MotionDataset) {
    if (!window.confirm(`Remove "${dataset.label}" from the local training dataset?`)) return;
    try {
      const response = await fetch(`${API}/training/datasets/${dataset.id}`, { method: "DELETE" });
      if (!response.ok) throw new Error(`Dataset removal failed (${response.status}): ${await response.text()}`);
      await refreshTraining();
      setStatus("Motion clip removed from the local dataset.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Could not remove the motion clip.");
      setStatusKind("error");
    }
  }

  async function refreshMocap() {
    const response = await fetch(`${API}/training/mocap/jobs`);
    if (!response.ok) throw new Error(`Motion capture jobs unavailable (${response.status})`);
    const data = await response.json();
    setMocapJobs(data.jobs as MotionCaptureJob[]);
    setMocapPoseModelAvailable(Boolean(data.pose_model_available));
    if (typeof data.max_video_bytes === "number") setMocapMaxVideoBytes(data.max_video_bytes);
    return data as { jobs: MotionCaptureJob[] };
  }

  async function uploadMocapVideo() {
    if (!mocapFile) {
      setStatus("Choose a video to capture motion from.");
      setStatusKind("error");
      return;
    }
    const label = mocapLabel.trim() || mocapFile.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ");
    const form = new FormData();
    form.append("file", mocapFile);
    form.append("label", label);
    form.append("description", mocapDescription.trim());
    form.append("source_fps", String(mocapFps));
    setIsUploadingMocap(true);
    setStatus("Uploading the video for motion capture...");
    setStatusKind("info");
    try {
      const response = await fetch(`${API}/training/mocap`, { method: "POST", body: form });
      if (!response.ok) throw new Error(`Motion capture upload failed (${response.status}): ${await response.text()}`);
      await refreshTraining();
      setMocapFile(null);
      setMocapLabel("");
      setMocapDescription("");
      if (mocapFileInput.current) mocapFileInput.current.value = "";
      setStatus("Video queued. The GPU pose model is extracting the motion.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Could not start the motion capture.");
      setStatusKind("error");
    } finally {
      setIsUploadingMocap(false);
    }
  }

  async function removeMocapJob(job: MotionCaptureJob) {
    if (!window.confirm(`Remove the capture job for "${job.label}"?`)) return;
    setMocapBusyJobId(job.id);
    try {
      const response = await fetch(`${API}/training/mocap/jobs/${job.id}`, { method: "DELETE" });
      if (!response.ok) throw new Error(`Capture removal failed (${response.status}): ${await response.text()}`);
      await refreshTraining();
      setStatus("Motion capture job removed.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Could not remove the motion capture job.");
      setStatusKind("error");
    } finally {
      setMocapBusyJobId(null);
    }
  }

  useEffect(() => {
    void refreshTraining().catch((error: unknown) => {
      setStatus(error instanceof Error ? error.message : "Local training status could not be loaded.");
      setStatusKind("error");
    });
  }, []);

  useEffect(() => {
    if (trainingStatus?.gen5?.ready) return;
    const retry = window.setInterval(async () => {
      try {
        const response = await fetch(API+"/training/status");
        if (response.ok) setTrainingStatus(await response.json());
      } catch { /* The local API may still be starting. */ }
    }, 5000);
    return () => window.clearInterval(retry);
  }, [trainingStatus?.gen5?.ready]);

  useEffect(() => {
    if (trainingStatus?.status !== "training") return;
    let active = true;
    let timer: number | undefined;
    async function pollTrainingStatus() {
      try {
        const response = await fetch(API+"/training/status");
        if (!response.ok) throw Error("Training status unavailable");
        const nextStatus:TrainingStatus = await response.json();
        if (!active) return;
        setTrainingStatus(nextStatus);
        if (nextStatus.status === "training") timer = window.setTimeout(pollTrainingStatus, 1000);
      } catch (error) {
        if (active) {
          timer=window.setTimeout(pollTrainingStatus,5000);
          setStatus(error instanceof Error ? error.message : "Local training status could not be loaded.");
          setStatusKind("error");
        }
      }
    }
    timer = window.setTimeout(pollTrainingStatus, 1200);
    return () => {
      active = false;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [trainingStatus?.status]);

  const mocapActive = mocapJobs.some((job) => job.status === "queued" || job.status === "running");
  useEffect(() => {
    if (!mocapActive) return;
    let alive = true;
    const timer = window.setInterval(() => {
      if (alive) void refreshTraining().catch(() => {});
    }, 1500);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [mocapActive]);


  return {trainingStatus,motionDatasets,trainingLabel,setTrainingLabel,trainingFile,setTrainingFile,
    trainingFolderFiles,setTrainingFolderFiles,rigProfile,setRigProfile,isUploadingFolder,
    isStartingGen5Training,startGen5Training,trainingFolderInput,addTrainingFolder,
    isUploadingTrainingData,trainingFileInput,addTrainingFile,mixamoSearch,setMixamoSearch,
    searchMixamoCatalog,isLoadingMixamo,mixamoCatalogLoaded,mixamoClips,mixamoBusyFilename,
    useMixamoClip,startLocalTraining,isStartingTraining,removeTrainingDataset,
    mocapJobs,mocapPoseModelAvailable,mocapMaxVideoBytes,mocapFile,setMocapFile,mocapLabel,
    setMocapLabel,mocapDescription,setMocapDescription,mocapFps,setMocapFps,isUploadingMocap,
    mocapFileInput,uploadMocapVideo,removeMocapJob,mocapBusyJobId,
    motionDatasetSearch,setMotionDatasetSearch,reload:()=>refreshTraining().catch(()=>{
      setStatus("Training service unavailable");setStatusKind("error");
    })};
}

export function TrainingPage({tools,tryClip}:{tools:ReturnType<typeof useTraining>;tryClip:(clip:MotionDataset)=>void}) {
  const {trainingStatus,motionDatasets,trainingLabel,setTrainingLabel,trainingFile,setTrainingFile,
    trainingFolderFiles,setTrainingFolderFiles,rigProfile,setRigProfile,isUploadingFolder,
    isStartingGen5Training,startGen5Training,trainingFolderInput,addTrainingFolder,
    isUploadingTrainingData,trainingFileInput,addTrainingFile,mixamoSearch,setMixamoSearch,
    searchMixamoCatalog,isLoadingMixamo,mixamoCatalogLoaded,mixamoClips,mixamoBusyFilename,
    useMixamoClip,startLocalTraining,isStartingTraining,removeTrainingDataset,
    mocapJobs,mocapPoseModelAvailable,mocapMaxVideoBytes,mocapFile,setMocapFile,mocapLabel,
    setMocapLabel,mocapDescription,setMocapDescription,mocapFps,setMocapFps,isUploadingMocap,
    mocapFileInput,uploadMocapVideo,removeMocapJob,mocapBusyJobId,
    motionDatasetSearch,setMotionDatasetSearch,reload}=tools;
  const [page,setPage]=useState(0);
  const [source,setSource]=useState("Local FBX");
  const second=trainingStatus?.gen3;
  const busy=trainingStatus?.status==="training" || isStartingTraining || isStartingGen5Training || isUploadingTrainingData || isUploadingFolder;
  const gen2Reason = !trainingStatus
    ? "Waiting for the training service."
    : !second?.can_train
      ? "Install PyTorch for training."
      : trainingStatus.dataset_count < 12
        ? "Gen 3 needs at least 12 motion clips."
        : busy
          ? "Training is already running."
          : "";
  const matchingMotionDatasets = useMemo(() => {
    const search = motionDatasetSearch.trim().toLocaleLowerCase();
    return search
      ? motionDatasets.filter((dataset) =>
        dataset.label.toLocaleLowerCase().includes(search) ||
        dataset.source_name.toLocaleLowerCase().includes(search))
      : motionDatasets;
  }, [motionDatasetSearch, motionDatasets]);

  const pages=Math.max(1,Math.ceil(matchingMotionDatasets.length/15));
  const current=Math.min(pages-1,page);
  const results=matchingMotionDatasets.slice(current*15,current*15+15);
  return <main className="training-page">
    <div className="training-wrap">
      <div className="title-row"><div><h1>Model training</h1><p>Manage the motion library and train your model on this computer.</p></div>
        <button className="secondary" onClick={reload}><RefreshCw/> Refresh</button></div>
      <div className="training-layout">
        <div className="train-side">
          <section>
            <h2><Cpu/> Gen 5 · Learn new motions</h2>
            <p>Train a compact motion adapter from the local library. New prompts are enabled only when the imported clips have a close label match.</p>
            <small>CUDA is used when available. Noisy clips are filtered and the current adapter stays active if validation rejects a candidate.</small>
            <small>{trainingStatus?.gen5?.library?.ready
              ? `Learned from ${trainingStatus.gen5.library.clips ?? 0} clips${trainingStatus.gen5.library.stale ? " · new library clips need retraining" : " · library current"}`
              : "No expanded motion library trained yet."}</small>
            {trainingStatus?.gen5?.library?.metrics && <small className="training-device">
              {trainingStatus.gen5.library.metrics.device} · pose validation {trainingStatus.gen5.library.metrics.angle_mae.toFixed(3)} rad · root {trainingStatus.gen5.library.metrics.root_mae.toFixed(3)} m · filtered {trainingStatus.gen5.library.metrics.skipped ?? 0} noisy clips
            </small>}
            {!!trainingStatus?.gen5?.library?.skipped_examples?.length && <small className="training-warning">
              Filtered example: {trainingStatus.gen5.library.skipped_examples[0].label} · {trainingStatus.gen5.library.skipped_examples[0].error}
            </small>}
            {trainingStatus?.gen5?.library?.training==="training" && <progress aria-label="Gen 5 motion-library training" max="1" value={trainingStatus.gen5.library.progress}/>}
            <button className="primary" disabled={busy || !trainingStatus?.dataset_count || !second?.can_train}
              onClick={()=>void startGen5Training()}>
              {isStartingGen5Training || trainingStatus?.gen5?.library?.training==="training" ? "Training Gen 5…" : "Train Gen 5 from library"}
            </button>
          </section>
          <section>
            {gen2Reason && <small className="training-warning">{gen2Reason}</small>}
            <h2>Gen 3 · Temporal model</h2>
            <small>{trainingStatus?.gen3?.ready ? "Ready · epoch "+trainingStatus.gen3.epoch : "Train with your motion library to enable Gen 3."}</small>
            <button className="primary" disabled={Boolean(gen2Reason)} onClick={()=>void startLocalTraining()}>Train Gen 3</button>
          </section>
          <section><h2><Cpu/> Training status</h2>
            <div className="stat"><span>Status</span><strong>{trainingStatus?.status ?? "Connecting…"}</strong></div>
            <div className="stat"><span>Training clips</span><strong>{trainingStatus?.dataset_count.toLocaleString() ?? "—"}</strong></div>
            <div className="stat"><span>FBX importer</span><strong>{trainingStatus?.blender_available?"Blender ready":"Unavailable"}</strong></div>
            {busy && <progress aria-label="Training progress" max="1" value={trainingStatus?.progress ?? 0}/>}
            <p>{trainingStatus?.message}</p>
          <small className="training-device">{trainingStatus?.training_device ?? "Local CPU"} · no cloud upload</small>

          </section>
          <section><h2><FilePlus2/> Add motions</h2>
            <div className="seg">{["Local FBX","Mixamo","Video mocap"].map(x=><button key={x} aria-pressed={x===source} onClick={()=>setSource(x)}>{x==="Mixamo"&&<CloudDownload/>}{x==="Video mocap"&&<Video/>}{x}</button>)}</div>
            {source!=="Video mocap" && !trainingStatus?.blender_available && <p>Install Blender to import FBX clips.</p>}
            {source==="Video mocap"?<>
          <input
            className="training-label"
            aria-label="Motion label"
            value={mocapLabel}
            onChange={(event) => setMocapLabel(event.target.value)}
            placeholder="Motion label, e.g. walking"
          />
          <input
            className="training-label"
            aria-label="Motion description"
            value={mocapDescription}
            onChange={(event) => setMocapDescription(event.target.value)}
            placeholder="Describe the motion for training (optional)"
          />
          <input
            ref={mocapFileInput}
            className="training-file"
            aria-label="Choose video"
            type="file"
            accept="video/*,.mp4,.mov,.avi,.mkv,.m4v,.webm"
            onChange={(event) => {
              const selected = event.target.files?.[0] ?? null;
              setMocapFile(selected);
              if (selected && !mocapLabel.trim()) {
                setMocapLabel(selected.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " "));
              }
            }}
          />
          <label className="field-label">Target FPS
            <input
              className="training-label"
              type="number"
              min={5}
              max={60}
              value={mocapFps}
              onChange={(event) => setMocapFps(Math.min(60, Math.max(5, Number(event.target.value) || 30)))}
            />
          </label>
          <button className="training-add" onClick={() => void uploadMocapVideo()} disabled={!mocapFile || isUploadingMocap || !mocapPoseModelAvailable}>
            {isUploadingMocap ? "Uploading video..." : "Capture motion from video"}
          </button>
          <small className="mixamo-license">
            The pose model runs on the GPU when available. Videos up to {(mocapMaxVideoBytes/1024/1024).toFixed(0)} MB.
          </small>
          {!mocapPoseModelAvailable && <small className="training-warning">The pose model is missing under storage/models.</small>}
          {mocapJobs.length > 0 && <div className="mocap-jobs">
            {mocapJobs.slice(0,6).map((job) => (
              <div className="mocap-job" key={job.id}>
                <span>
                  <b>{job.label}</b>
                  <small>{job.status}{job.device?` · ${job.device}`:""}{job.frame_count?` · ${job.frame_count} frames`:""}</small>
                  {job.status==="queued"||job.status==="running"
                    ? <progress aria-label={`Capture ${job.label}`} max="1" value={job.progress}/>
                    : <small>{job.message}</small>}
                </span>
                <button
                  disabled={job.status==="queued"||job.status==="running"||mocapBusyJobId===job.id}
                  title="Remove this capture job"
                  onClick={()=>void removeMocapJob(job)}
                ><Trash2/></button>
              </div>
            ))}
          </div>}
            </>: <fieldset disabled={busy}>{source==="Local FBX"?<>
          <input
            className="training-label"
            aria-label="Motion label"
            value={trainingLabel}
            onChange={(event) => setTrainingLabel(event.target.value)}
            placeholder="Motion label, e.g. walking"
          />
          <input
            ref={trainingFileInput}
            className="training-file"
            aria-label="Choose FBX animation"
            type="file"
            accept=".fbx"
            onChange={(event) => {
              const selected = event.target.files?.[0] ?? null;
              setTrainingFile(selected);
              if (selected && !trainingLabel.trim()) {
                setTrainingLabel(selected.name.replace(/\.fbx$/i, "").replace(/[_-]+/g, " "));
              }
            }}
          />
          <button className="training-add" onClick={() => void addTrainingFile()} disabled={!trainingFile || isUploadingTrainingData || !trainingStatus?.blender_available}>
            {isUploadingTrainingData ? "Importing FBX..." : "Add FBX to dataset"}
          </button>
          <div className="training-folder-import">
            <label className="field-label">Source rig profile
              <select className="training-label" value={rigProfile} onChange={(event)=>setRigProfile(event.target.value as typeof rigProfile)}>
                <option value="auto">Auto-detect Mixamo / Unity / Unreal</option>
                <option value="mixamo">Mixamo</option>
                <option value="unity">Unity Humanoid</option>
                <option value="unreal">Unreal Mannequin / Manny</option>
              </select>
            </label>
            <input ref={trainingFolderInput} className="training-file" aria-label="Choose an FBX folder" type="file" multiple accept=".fbx"
              style={{display:"none"}}
              onChange={(event)=>setTrainingFolderFiles(Array.from(event.target.files ?? []).filter((file)=>file.name.toLowerCase().endsWith(".fbx")))} />
            <button className="secondary" type="button" disabled={busy || !trainingStatus?.blender_available}
              onClick={()=>{const input=trainingFolderInput.current;if(input){input.setAttribute("webkitdirectory","");input.click();}}}><FolderOpen/> Choose FBX folder</button>
            {trainingFolderFiles.length>0 && <>
              <small>{trainingFolderFiles.length} FBX files selected. Folder names and filenames are used to suggest motion labels.</small>
              <div className="training-folder-preview">{trainingFolderFiles.slice(0,4).map((file)=>
                <small key={(file as File & {webkitRelativePath?:string}).webkitRelativePath || file.name}>
                  {(file as File & {webkitRelativePath?:string}).webkitRelativePath || file.name}
                </small>)}
                {trainingFolderFiles.length>4 && <small>and {trainingFolderFiles.length-4} more…</small>}
              </div>
            </>}
            <button className="training-add" onClick={()=>void addTrainingFolder()} disabled={!trainingFolderFiles.length || busy || !trainingStatus?.blender_available}>
              {isUploadingFolder ? "Importing folder…" : "Import folder to motion library"}
            </button>
          </div>

            </>:<>
          <div className="mixamo-browser">
            <label className="field-label">Mixamo dataset
              <input
                className="training-label"
                value={mixamoSearch}
                onChange={(event) => setMixamoSearch(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter") void searchMixamoCatalog();
                }}
                placeholder="Search motions, e.g. walking"
              />
            </label>
            <button className="training-add" onClick={() => void searchMixamoCatalog()} disabled={isLoadingMixamo}>
              {isLoadingMixamo ? "Loading catalog..." : "Browse Mixamo clips"}
            </button>
            <small className="mixamo-license">
              Selected FBX files are cached locally. Review and comply with the dataset and Mixamo terms.
            </small>
            {mixamoCatalogLoaded && (
              mixamoClips.length > 0 ? (
                <div className="mixamo-results">
                  {mixamoClips.map((clip) => (
                    <div className="mixamo-clip" key={clip.filename}>
                      <span><b>{clip.label}</b><small>{clip.filename} · {clip.frames} frames</small></span>
                      <div>
                        <button
                          onClick={() => void useMixamoClip(clip, false)}
                          disabled={clip.downloaded || mixamoBusyFilename !== null}
                          title="Download this FBX into the local cache"
                        >{mixamoBusyFilename === clip.filename ? "Working..." : clip.downloaded ? "Downloaded" : "Download"}</button>
                        <button
                          onClick={() => void useMixamoClip(clip, true)}
                          disabled={!trainingStatus?.blender_available || mixamoBusyFilename !== null}
                          title={!trainingStatus?.blender_available ? "Blender is required to import FBX motion" : "Download and add this motion to training"}
                        >Add to training</button>
                      </div>
                    </div>
                  ))}
                </div>
              ) : <small className="mixamo-license">No matching clips found.</small>
            )}
          </div>

            </>}</fieldset>}
          </section>
        </div>
        <section className="dataset"><div className="title-row"><h2><Database/> Motion dataset</h2><span>{matchingMotionDatasets.length.toLocaleString()} clips</span></div>
          <label className="search"><Search/><input placeholder="Search by motion or source file" aria-label="Search local motion clips" value={motionDatasetSearch} onChange={e=>{setPage(0);setMotionDatasetSearch(e.target.value)}}/></label>
          <div className="clip-row labels"><span>Motion</span><span>Frames</span><span>FPS</span><span>Actions</span></div>
          {results.map(d=><div className="clip-row" key={d.id}>
            <div><b>{d.label}</b><small title={d.source_name}>{d.source_name}</small>{d.description && <small>{d.description}</small>}</div>
            <span>{d.frame_count}</span><span>{d.source_fps.toFixed(0)}</span>
            <div><button title={"Use in studio: "+d.label} onClick={()=>tryClip(d)}><ArrowUpRight/></button>
            <button disabled={busy} title={"Remove "+d.label} onClick={()=>removeTrainingDataset(d)}><Trash2/></button></div>
          </div>)}
          {!results.length && <p>{motionDatasets.length?"No matching clips.":"Import an FBX clip to start your library."}</p>}
          <div className="pager"><button className="secondary" disabled={!current} onClick={()=>setPage(current-1)}>Previous</button>
            <span>Page {current+1} of {pages}</span>
            <button className="secondary" disabled={current>=pages-1} onClick={()=>setPage(current+1)}>Next</button></div>
        </section>
      </div>
    </div>
  </main>;
}
