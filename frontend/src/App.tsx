import leafScan from "./assets/evs_cover_01_ai_leaf_scan.webp";
import leafHealth from "./assets/evs_cover_02_leaf_health.webp";
import digitalBotanical from "./assets/evs_cover_03_digital_botanical.webp";
import carefulObservation from "./assets/evs_cover_05_careful_observation.webp";
import { LeafDiagnosticTool } from "@/components/LeafDiagnosticTool";
import EditorialHero from "@/components/ui/editorial-hero";

const processSteps = [
  {
    number: "01",
    title: "Frame & upload",
    description:
      "Capture a clear photograph of any leaf on your balcony or terrace garden—from tulsi and curry leaf to tomato and hibiscus.",
    image: leafHealth,
    alt: "Close observation of a healthy leaf in daylight",
  },
  {
    number: "02",
    title: "Two-stage vision",
    description:
      "A YOLO26 detector isolates the leaf from background clutter before an EfficientNet-B0 classifier evaluates subtle signs of blight, rust, rot, or viral curl.",
    image: digitalBotanical,
    alt: "A leaf with an illustrative digital diagnostic overlay",
  },
  {
    number: "03",
    title: "Local care guidance",
    description:
      "Review the top-three diagnostic probabilities alongside actionable, region-aware treatment steps to help your plant recover before disease spreads.",
    image: carefulObservation,
    alt: "A single leaf framed for careful visual inspection",
  },
];

const supportedPlants = [
  "Tomato",
  "Aloe Vera",
  "Hibiscus",
  "Tulsi",
  "Curry Leaf",
  "Coriander",
  "Green Chilli",
  "Pepper",
  "Rose",
];

function App() {
  return (
    <div className="page-shell">
      <EditorialHero />

      <main>
        <section
          id="how-it-works"
          className="editorial-section process-section"
        >
          <div className="section-container">
            <div className="section-heading-row">
              <div>
                <p className="section-kicker">A small ritual, made clearer</p>
                <h2 className="section-title">
                  A little more <span className="serif-italic">carefully</span>{" "}
                  observed.
                </h2>
              </div>
              <p className="section-intro">
                From a single photograph to a more confident next step, each
                part of the scan is designed to feel simple and considered.
              </p>
            </div>
            <div className="process-grid">
              {processSteps.map((step) => (
                <article className="process-card" key={step.number}>
                  <img
                    className="process-image"
                    src={step.image}
                    alt={step.alt}
                    loading="lazy"
                  />
                  <div className="process-content">
                    <span className="step-index">{step.number} · Step</span>
                    <h3>{step.title}</h3>
                    <p>{step.description}</p>
                  </div>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section
          id="supported-plants"
          className="editorial-section section-container"
        >
          <div className="scope-layout">
            <div className="scope-image-wrap">
              <img
                className="scope-image"
                src={leafScan}
                alt="A leaf being framed for a botanical health scan"
                loading="lazy"
              />
            </div>
            <div className="scope-copy">
              <p className="section-kicker">Made for everyday growing</p>
              <h2 className="section-title">
                Built for <span className="serif-italic">balcony</span>{" "}
                gardens.
              </h2>
              <p>
                Trained across <strong>21 distinct health and disease states</strong>{" "}
                covering everyday Indian kitchen herbs, ornamentals, and
                fruiting crops—including Tomato, Aloe Vera, Hibiscus, Tulsi,
                Curry Leaf, Coriander, Green Chilli, Pepper, and Rose.
              </p>
              <div className="plant-list" aria-label="Supported plant examples">
                {supportedPlants.map((plant) => (
                  <span className="plant-chip" key={plant}>
                    {plant}
                  </span>
                ))}
                <span className="plant-chip">+ 12 more classes</span>
              </div>
            </div>
          </div>
        </section>

        <section id="scanner" className="editorial-section scanner-section">
          <div className="section-container">
            <div className="scanner-heading">
              <p className="section-kicker">A closer look at your garden</p>
              <h2 className="section-title">
                Begin with one <span className="serif-italic">leaf.</span>
              </h2>
              <p>
                Upload a daylight photograph to see a focused leaf scan, the
                leading diagnostic signals, and care guidance for your garden.
              </p>
            </div>
            <div className="mx-auto max-w-4xl">
              <LeafDiagnosticTool />
              <p className="disclaimer">
                <em>
                  Note: Predictions represent automated visual estimates
                  intended for home gardening guidance. Always verify severe
                  crop infections before applying chemical treatments.
                </em>
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="section-container site-footer">
        <span>UrbanLeaf · A thoughtful companion for the home garden</span>
        <a className="header-link" href="#top">
          Back to top ↑
        </a>
      </footer>
    </div>
  );
}

export default App;
