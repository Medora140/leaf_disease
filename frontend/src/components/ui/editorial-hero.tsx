import { useEffect, useRef } from "react";
import { ArrowDown, ArrowUpRight, Leaf } from "lucide-react";
import urbanGarden from "../../assets/evs_cover_04_urban_garden.webp";

export function EditorialHero() {
  const heroRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const hero = heroRef.current;
    if (!hero) return;

    let frame = 0;
    const updateProgress = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const progress = Math.min(
          1,
          Math.max(0, -hero.getBoundingClientRect().top / window.innerHeight),
        );
        hero.style.setProperty("--scroll-progress", progress.toFixed(3));
      });
    };

    window.addEventListener("scroll", updateProgress, { passive: true });
    window.addEventListener("resize", updateProgress);
    updateProgress();
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", updateProgress);
      window.removeEventListener("resize", updateProgress);
    };
  }, []);

  return (
    <>
      <header className="site-header">
        <a className="brand-mark" href="#top" aria-label="UrbanLeaf home">
          <Leaf aria-hidden="true" />
          <span>urbanleaf</span>
        </a>
        <a className="header-link" href="#how-it-works">
          A gentler way to grow
        </a>
      </header>
      <section ref={heroRef} id="top" className="hero-section section-container">
        <div className="hero-copy">
          <p className="eyebrow">Urban botanical diagnostics ·</p>
          <h1 className="hero-title">
            Healthy leaves <span className="serif-italic">change</span>{" "}
            everything.
          </h1>
          <p className="hero-description">
            An automated two-stage vision system built for home gardeners.
            Upload a leaf photo to detect regions of stress, identify 21 plant
            conditions, and receive practical care guidance tailored to
            Bangalore’s climate.
          </p>
          <div className="hero-actions">
            <a className="inline-flex items-center gap-2 rounded-full bg-primary px-5 py-3 text-sm font-medium text-primary-foreground transition-colors hover:bg-primary/90" href="#scanner">
              Scan a Leaf <ArrowUpRight size={16} aria-hidden="true" />
            </a>
            <a className="hero-secondary" href="#supported-plants">
              Explore 21 Supported Classes <span aria-hidden="true">↓</span>
            </a>
          </div>
        </div>
        <figure className="hero-image-wrap">
          <img
            className="hero-image"
            src={urbanGarden}
            alt="A gardener inspecting a tomato plant in an urban terrace garden"
          />
          <figcaption className="image-caption">
            <span>Observation begins at home</span>
            <span>Bengaluru, India</span>
          </figcaption>
        </figure>
        <a className="scroll-note" href="#how-it-works">
          <ArrowDown size={14} aria-hidden="true" />
          Scroll to explore
        </a>
      </section>
    </>
  );
}

export default EditorialHero;
