interface RecognitionPanelProps {
  text: string;
  confidence: number;
  isSpeaking: boolean;
  fontSize: string;
}

export function RecognitionPanel({
  text,
  confidence,
  isSpeaking,
  fontSize,
}: RecognitionPanelProps) {
  const textSizeClass =
    fontSize === 'xlarge'
      ? 'text-4xl'
      : fontSize === 'large'
      ? 'text-2xl'
      : 'text-xl';

  const confidenceColor =
    confidence > 0.8
      ? 'bg-green-500'
      : confidence > 0.5
      ? 'bg-yellow-500'
      : 'bg-red-500';

  const confidenceLabel =
    confidence > 0.8
      ? 'High'
      : confidence > 0.5
      ? 'Medium'
      : 'Low';

  return (
    <div className="bg-gray-800/50 backdrop-blur-sm rounded-2xl p-6 border border-gray-700/50">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-gray-400 text-sm font-medium uppercase tracking-wider">
          Recognized Text
        </h3>
        {isSpeaking && (
          <span className="text-green-400 text-xs bg-green-500/10 px-2 py-1 rounded-full border border-green-500/20">
            Processing...
          </span>
        )}
      </div>

      {/* Main text display */}
      <div className="min-h-[80px] flex items-center">
        {text ? (
          <p className={`${textSizeClass} font-semibold text-white leading-relaxed`}>
            {text}
            <span className="animate-pulse text-indigo-400">|</span>
          </p>
        ) : (
          <p className="text-gray-500 text-lg italic">
            Start speaking silently to see text here...
          </p>
        )}
      </div>

      {/* Confidence bar */}
      {text && (
        <div className="mt-4 space-y-2">
          <div className="flex justify-between items-center text-xs">
            <span className="text-gray-400">Confidence</span>
            <span className="text-gray-300 font-mono">
              {(confidence * 100).toFixed(1)}% — {confidenceLabel}
            </span>
          </div>
          <div className="h-2 bg-gray-700 rounded-full overflow-hidden">
            <div
              className={`h-full ${confidenceColor} rounded-full fill-bar transition-all duration-300`}
              style={{ width: `${confidence * 100}%` }}
            />
          </div>
        </div>
      )}
    </div>
  );
}
