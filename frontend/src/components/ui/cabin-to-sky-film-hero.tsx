import { Fragment, useEffect, useRef, useState } from "react";
import { ArrowDown, ArrowUpRight, Leaf, Volume2, VolumeX } from "lucide-react";
import wideFilm from "@/assets/film/leaves-wide.mp4";
import portraitFilm from "@/assets/film/leaves-portrait.mp4";
import wideStart from "@/assets/film/wide-start.webp";
import wideEnd from "@/assets/film/wide-end.webp";
import portraitStart from "@/assets/film/portrait-start.webp";
import portraitEnd from "@/assets/film/portrait-end.webp";
import "./botanical-film.css";

function follow(current: number, target: number, dt: number, tau: number) {
  const next = current + (target - current) * (1 - Math.exp(-dt / tau));
  return Math.abs(target - next) < 2e-5 ? target : next;
}

/* Static film grain: generated once, one texel per device pixel, never
   animated. Plain alpha (no blend mode), so the compositor only stacks it
   over the video layer and nothing is repainted per frame. */
function grainTile(size = 128, strength = 9): string {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";
  const img = ctx.createImageData(size, size);
  const d = img.data;
  for (let i = 0; i < size * size; i++) {
    const v = Math.random() < 0.5 ? 0 : 255;
    d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = v;
    d[i * 4 + 3] = Math.random() * strength; // 9: ≤ 3.5 %, ~1.8 % on average
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL("image/png");
}

function Split({ text }: { text: string }) {
  const words = text.split(" ");
  return (
    <>
      {words.map((w, i) => {
        const accent = w.length > 2 && w.startsWith("*") && w.endsWith("*");
        return (
          <Fragment key={i}>
            <span className={`air-w${accent ? " accent" : ""}`} data-w>
              {accent ? w.slice(1, -1) : w}
            </span>
            {i < words.length - 1 ? " " : null}
          </Fragment>
        );
      })}
    </>
  );
}

const clamp = (value: number) => Math.max(0, Math.min(1, value));
const smooth = (value: number) => {
  const t = clamp(value);
  return t * t * (3 - 2 * t);
};

function usePreference(query: string) {
  const [matches, setMatches] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const media = window.matchMedia(query);
    const update = () => setMatches(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, [query]);
  return matches;
}

function FilmNav() {
  return (
    <header className="film-nav">
      <a className="film-brand" href="#top" aria-label="UrbanLeaf home"><Leaf aria-hidden="true" />UrbanLeaf</a>
      <nav aria-label="Main navigation">
        <a className="film-nav-secondary" href="#how-it-works">How it works</a>
        <a className="film-nav-secondary" href="#supported-plants">Plant guide</a>
        <a className="film-scan" href="#scanner">Scan a leaf <ArrowUpRight size={16} aria-hidden="true" /></a>
      </nav>
    </header>
  );
}

function Titles({ final = false }: { final?: boolean }) {
  return final ? (
    <>
      <h2 className="film-title">Care for your<br /><em>garden.</em></h2>
      <p>Explore the plants UrbanLeaf recognizes and their care guidance.</p>
    </>
  ) : (
    <>
      <h1 className="film-title"><Split text="Read your" /><br /><em><Split text="leaves." /></em></h1>
      <p>Scan a leaf from your garden to explore its health and find care guidance for Bengaluru.</p>
    </>
  );
}

function Still({ end = false }: { end?: boolean }) {
  return <picture aria-hidden="true"><source media="(max-aspect-ratio: 4/5)" srcSet={end ? portraitEnd : portraitStart} /><img className="film-media" alt="" fetchPriority={end ? "auto" : "high"} src={end ? wideEnd : wideStart} /></picture>;
}

// Generate a soft breeze on demand. Audio is suspended when the film leaves the viewport.
function createBreeze() {
  const context = new AudioContext();
  const length = context.sampleRate * 3;
  const buffer = context.createBuffer(1, length, context.sampleRate);
  const samples = buffer.getChannelData(0);
  for (let i = 0; i < length; i++) samples[i] = Math.random() * 2 - 1;
  const noise = context.createBufferSource();
  noise.buffer = buffer;
  noise.loop = true;
  const filter = context.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = 680;
  const gain = context.createGain();
  gain.gain.value = 0.055;
  noise.connect(filter).connect(gain).connect(context.destination);
  noise.start();
  return { context, filter };
}

function Film() {
  const run = useRef<HTMLElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const grain = useRef<HTMLDivElement>(null);
  const audio = useRef<ReturnType<typeof createBreeze> | null>(null);
  const portrait = usePreference("(max-aspect-ratio: 4/5)");
  const [sound, setSound] = useState(false);
  const [failed, setFailed] = useState(false);
  const [canSound] = useState(() => typeof AudioContext !== "undefined");
  useEffect(() => {
    return () => { void audio.current?.context.close().catch(() => {}); audio.current = null; };
  }, []);
  useEffect(() => {
    const node = stage.current;
    if (!node || !sound || !audio.current) return;
    const ctx = audio.current.context;
    let visible = true;
    function sync() {
      if (ctx.state === "closed") return;
      if (visible && !document.hidden) void ctx.resume().catch(() => {});
      else void ctx.suspend().catch(() => {});
    }
    const observer = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; sync(); });
    observer.observe(node);
    document.addEventListener("visibilitychange", sync);
    return () => { observer.disconnect(); document.removeEventListener("visibilitychange", sync); };
  }, [sound]);
  useEffect(() => {
    const section = run.current;
    const frame = stage.current;
    const film = video.current;
    if (!section || !frame || !film) return;
    setFailed(false);
    if (grain.current && !grain.current.style.backgroundImage) grain.current.style.backgroundImage = "url(" + grainTile(96, 6) + ")";
    let raf = 0;
    let progress = -1;
    let then = 0;
    let lastFrame = -1;
    const render = (now: number) => {
      raf = 0;
      const bounds = section.getBoundingClientRect();
      const target = clamp(-bounds.top / Math.max(1, bounds.height - frame.clientHeight));
      progress = progress < 0 ? target : follow(progress, target, Math.min((now - then) / 1000, 0.1), 0.065);
      then = now;
      const filmProgress = clamp(progress / 0.92);
      const duration = Number.isFinite(film.duration) ? film.duration : 0;
      const index = Math.round(filmProgress * Math.max(0, Math.floor(duration * 24) - 2));
      if (duration && !film.seeking && index !== lastFrame) {
        film.currentTime = (index + 0.5) / 24;
        lastFrame = index;
      }
      const opening = 1 - smooth((progress - 0.10) / 0.12);
      const middle = smooth((progress - 0.39) / 0.12) * (1 - smooth((progress - 0.62) / 0.13));
      const final = smooth((progress - 0.75) / 0.10);
      frame.style.setProperty("--open", String(opening));
      frame.style.setProperty("--middle", String(middle));
      frame.style.setProperty("--final", String(final));
      frame.style.setProperty("--inset", (smooth((progress - 0.93) / 0.07) * 3).toFixed(3) + "%");
      frame.style.setProperty("--progress", String(filmProgress));
      if (audio.current && audio.current.context.state === "running") {
        audio.current.filter.frequency.setTargetAtTime(550 + 500 * filmProgress, audio.current.context.currentTime, 0.18);
      }
      if (progress !== target) schedule();
    };
    function schedule() { if (!raf) raf = requestAnimationFrame(render); }
    const resize = new ResizeObserver(schedule);
    resize.observe(frame);
    window.addEventListener("scroll", schedule, { passive: true });
    film.addEventListener("loadeddata", schedule);
    film.addEventListener("seeked", schedule);
    schedule();
    return () => {
      resize.disconnect(); window.removeEventListener("scroll", schedule);
      film.removeEventListener("loadeddata", schedule); film.removeEventListener("seeked", schedule);
      cancelAnimationFrame(raf);
    };
  }, [portrait]);

  const toggleSound = async () => {
    try {
      const breeze = audio.current ??= createBreeze();
      if (sound) await breeze.context.suspend();
      else await breeze.context.resume();
      setSound(!sound);
    } catch { setSound(false); }
  };

  return (
    <section className="film-run" ref={run} aria-label="A closer look at leaf health">
      <div className="film-stage" ref={stage}>
        <div className="film-picture">
          <Still />
          <video className="film-media" ref={video} key={String(portrait)} hidden={failed}
            src={portrait ? portraitFilm : wideFilm} poster={portrait ? portraitStart : wideStart}
            onError={() => setFailed(true)} preload="auto" muted playsInline disablePictureInPicture aria-hidden="true" />
          <div className="film-grain" ref={grain} />
          <div className="film-shade" />
        </div>
        <FilmNav />
        <div className="film-copy film-opening"><Titles /></div>
        <div className="film-copy film-middle"><h2 className="film-title">Look a little<br /><em>closer.</em></h2><p>The detector looks for a leaf, then the classifier compares it with 21 possible labels.</p></div>
        <div className="film-copy film-final"><Titles final /></div>
        <div className="film-controls">
          <a href="#how-it-works"><span className="film-disc"><ArrowDown size={17} /></span>Explore the guide</a>
          {canSound && <button type="button" aria-pressed={sound} onClick={() => void toggleSound()}>{sound ? <Volume2 size={17} /> : <VolumeX size={17} />} Sound {sound ? "on" : "off"}</button>}
        </div>
        <div className="film-track" aria-hidden="true" />
      </div>
    </section>
  );
}

export function CabinToSkyFilmHero() {
  const reduce = usePreference("(prefers-reduced-motion: reduce)");
  return <div id="top" className="botanical-film">{reduce ? <>
    <section className="film-still"><Still /><div className="film-shade" /><FilmNav /><div className="film-copy"><Titles /></div></section>
    <section className="film-still film-still-end"><Still end /><div className="film-shade" /><div className="film-copy"><Titles final /></div></section>
  </> : <Film />}</div>;
}

export default CabinToSkyFilmHero;

