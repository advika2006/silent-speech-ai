import { useEffect, useRef } from 'react';

interface WebcamViewProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  isStreaming: boolean;
  lipDetected: boolean;
  lipBbox: number[] | null;
  isSpeaking: boolean;
}

export function WebcamView({
  videoRef,
  canvasRef,
  isStreaming,
  lipDetected,
  lipBbox,
  isSpeaking,
}: WebcamViewProps) {
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!overlayCanvasRef.current || !lipBbox || !lipDetected) return;

    const canvas = overlayCanvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const video = videoRef.current;
    if (!video) return;

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw lip bounding box
    const [x, y, w, h] = lipBbox;
    ctx.strokeStyle = isSpeaking ? '#10b981' : '#6366f1';
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);

    // Draw detection indicator
    ctx.fillStyle = isSpeaking ? '#10b981' : '#6366f1';
    ctx.beginPath();
    ctx.arc(x + w + 10, y, 6, 0, Math.PI * 2);
    ctx.fill();
  }, [lipBbox, lipDetected, isSpeaking, videoRef]);

  return (
    <div className="relative rounded-2xl overflow-hidden bg-gray-900 shadow-2xl">
      {/* Video feed */}
      <video
        ref={videoRef}
        className="w-full h-auto transform -scale-x-100"
        playsInline
        muted
        autoPlay
      />

      {/* Hidden canvas for frame capture */}
      <canvas ref={canvasRef} className="hidden" />

      {/* Overlay canvas for lip detection visualization */}
      <canvas
        ref={overlayCanvasRef}
        className="absolute top-0 left-0 w-full h-full transform -scale-x-100 pointer-events-none"
      />

      {/* Status overlay */}
      <div className="absolute top-3 left-3 flex items-center gap-2">
        <div
          className={`w-3 h-3 rounded-full ${
            isStreaming ? 'bg-red-500 pulse-ring' : 'bg-gray-500'
          }`}
        />
        <span className="text-white text-xs font-medium bg-black/50 px-2 py-1 rounded-full">
          {isStreaming ? 'LIVE' : 'OFFLINE'}
        </span>
      </div>

      {/* Lip detection status */}
      <div className="absolute top-3 right-3">
        <span
          className={`text-xs font-medium px-2 py-1 rounded-full ${
            lipDetected
              ? 'bg-green-500/20 text-green-400 border border-green-500/30'
              : 'bg-yellow-500/20 text-yellow-400 border border-yellow-500/30'
          }`}
        >
          {lipDetected ? 'Lips Detected' : 'No Face'}
        </span>
      </div>

      {/* Speaking indicator */}
      {isSpeaking && (
        <div className="absolute bottom-3 left-1/2 transform -translate-x-1/2">
          <div className="flex items-center gap-2 bg-green-500/20 border border-green-500/30 px-3 py-1.5 rounded-full">
            <div className="flex gap-0.5">
              {[1, 2, 3, 4, 5].map((i) => (
                <div
                  key={i}
                  className="w-1 bg-green-400 rounded-full"
                  style={{
                    height: `${8 + Math.random() * 12}px`,
                    animation: `pulse-ring ${0.5 + i * 0.1}s ease-in-out infinite`,
                  }}
                />
              ))}
            </div>
            <span className="text-green-400 text-xs font-medium">Speaking</span>
          </div>
        </div>
      )}

      {/* No camera placeholder */}
      {!isStreaming && (
        <div className="absolute inset-0 flex items-center justify-center bg-gray-900/90">
          <div className="text-center">
            <svg
              className="w-16 h-16 text-gray-500 mx-auto mb-3"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={1.5}
                d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z"
              />
            </svg>
            <p className="text-gray-400 text-sm">Camera not started</p>
            <p className="text-gray-500 text-xs mt-1">Click "Start Camera" to begin</p>
          </div>
        </div>
      )}
    </div>
  );
}
