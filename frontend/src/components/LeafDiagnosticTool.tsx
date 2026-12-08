import { useEffect, useRef, useState, type DragEvent, type ChangeEvent } from "react";
import { AlertCircle, Check, FileImage, LoaderCircle, ScanLine, Upload } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";

type PredictionItem = {
  class_name: string;
  confidence: number;
};

type Diagnosis = {
  annotated_image_base64: string;
  predicted_class: string;
  top_predictions: PredictionItem[];
  detection_status: "leaf_detected" | "full_image_fallback";
  remedy: {
    plant: string;
    issue: string;
    action: string;
  };
};

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "";
const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const ACCEPTED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];

function isSupportedImage(file: File) {
  const extension = file.name.toLowerCase().slice(file.name.lastIndexOf("."));
  return ACCEPTED_TYPES.includes(file.type) || ACCEPTED_EXTENSIONS.includes(extension);
}

function formatClassName(className: string) {
  return className.replaceAll("_", " ");
}

export function LeafDiagnosticTool() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState<Diagnosis | null>(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    setPreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  const acceptFile = (nextFile?: File) => {
    if (!nextFile) return;
    if (!isSupportedImage(nextFile)) {
      setError("Choose a JPG, PNG, or WEBP image to continue.");
      return;
    }
    setFile(nextFile);
    setResult(null);
    setError("");
  };

  const onFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    acceptFile(event.target.files?.[0]);
    event.target.value = "";
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    acceptFile(event.dataTransfer.files[0]);
  };

  const runDiagnosis = async () => {
    if (!file) {
      setError("Choose a leaf photograph before starting the scan.");
      return;
    }

    setIsLoading(true);
    setError("");
    try {
      const body = new FormData();
      body.append("file", file);
      const response = await fetch(`${API_BASE_URL}/api/predict`, {
        method: "POST",
        body,
      });
      if (!response.ok) {
        const payload: { detail?: string } = await response.json();
        throw new Error(payload.detail ?? "The diagnostic server could not process this image.");
      }
      setResult((await response.json()) as Diagnosis);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The diagnostic server could not process this image.",
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <Card className="diagnostic-card">
      <CardHeader>
        <div className="flex items-start justify-between gap-4">
          <div>
            <CardTitle className="text-xl tracking-tight text-[#34463a]">
              Leaf health scan
            </CardTitle>
            <CardDescription className="mt-1.5 text-sm leading-relaxed">
              A focused photo is all the diagnostic needs to begin.
            </CardDescription>
          </div>
          <Badge variant="secondary" className="gap-1.5 font-normal">
            <ScanLine size={13} aria-hidden="true" />
            Two-stage vision
          </Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-5">
        <input
          ref={inputRef}
          className="sr-only"
          type="file"
          accept="image/jpeg,image/png,image/webp"
          onChange={onFileChange}
          aria-label="Choose a leaf photograph"
        />
        <div
          className="dropzone"
          data-dragging={isDragging}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              inputRef.current?.click();
            }
          }}
          role="button"
          tabIndex={0}
          aria-label="Drop a leaf photograph here, or browse files"
        >
          <span className="dropzone-icon">
            <Upload size={19} aria-hidden="true" />
          </span>
          <span className="dropzone-title">
            Drop a leaf photograph here, or browse files
          </span>
          <span className="dropzone-hint">
            Supports JPG, PNG, and WEBP · Clear daylight photos yield the best
            leaf detection
          </span>
          {file && (
            <span className="file-preview">
              {previewUrl ? (
                <img src={previewUrl} alt="" />
              ) : (
                <FileImage size={24} aria-hidden="true" />
              )}
              <span className="file-preview-name">{file.name}</span>
            </span>
          )}
        </div>

        {error && (
          <div
            className="flex items-center gap-2 rounded-lg border border-[#f0d7d2] bg-[#fff9f7] px-3 py-2.5 text-sm text-[#9b4942]"
            role="alert"
          >
            <AlertCircle size={16} aria-hidden="true" />
            {error}
          </div>
        )}

        <Button
          type="button"
          className="w-full rounded-full"
          onClick={runDiagnosis}
          disabled={!file || isLoading}
        >
          {isLoading ? (
            <>
              <LoaderCircle className="animate-spin" aria-hidden="true" />
              Reading your leaf…
            </>
          ) : (
            <>
              <ScanLine aria-hidden="true" />
              Run diagnosis
            </>
          )}
        </Button>

        {result && (
          <section className="space-y-5 border-t border-border pt-5" aria-live="polite">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-xs uppercase tracking-[0.16em] text-muted-foreground">
                  Most likely
                </p>
                <h3 className="mt-1 text-lg font-semibold capitalize text-[#34463a]">
                  {formatClassName(result.predicted_class)}
                </h3>
              </div>
              <Badge
                variant={result.detection_status === "leaf_detected" ? "default" : "outline"}
                className="gap-1.5"
              >
                {result.detection_status === "leaf_detected" ? (
                  <Check size={13} aria-hidden="true" />
                ) : (
                  <ScanLine size={13} aria-hidden="true" />
                )}
                {result.detection_status === "leaf_detected"
                  ? "Leaf detected"
                  : "Full-image analysis"}
              </Badge>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              {previewUrl && (
                <figure className="space-y-2">
                  <figcaption className="text-xs font-medium text-muted-foreground">
                    Your photograph
                  </figcaption>
                  <img className="result-image" src={previewUrl} alt="Uploaded leaf" />
                </figure>
              )}
              <figure className="space-y-2">
                <figcaption className="text-xs font-medium text-muted-foreground">
                  YOLO26 leaf localization
                </figcaption>
                <img
                  className="result-image"
                  src={`data:image/jpeg;base64,${result.annotated_image_base64}`}
                  alt="YOLO26 annotated leaf photograph"
                />
              </figure>
            </div>

            <div className="rounded-xl border border-border bg-[#fbfcfa] p-4 sm:p-5">
              <p className="mb-4 text-sm font-semibold text-[#405247]">
                Top diagnostic signals
              </p>
              {result.top_predictions.map((prediction, index) => (
                <div className="prediction-row" key={prediction.class_name}>
                  <div className="prediction-label">
                    <span className="capitalize">
                      {index + 1}. {formatClassName(prediction.class_name)}
                    </span>
                    <span>{prediction.confidence.toFixed(2)}%</span>
                  </div>
                  <Progress value={prediction.confidence} aria-label={`${prediction.class_name} confidence`} />
                </div>
              ))}
            </div>

            <div className="rounded-xl bg-[#edf2eb] p-4 sm:p-5">
              <p className="text-xs font-semibold uppercase tracking-[0.14em] text-[#758678]">
                Local care guidance · {result.remedy.plant}
              </p>
              <h4 className="mt-2 font-semibold text-[#394b3e]">
                {result.remedy.issue}
              </h4>
              <p className="remedy-copy mt-2">{result.remedy.action}</p>
            </div>
          </section>
        )}
      </CardContent>
    </Card>
  );
}

export default LeafDiagnosticTool;
