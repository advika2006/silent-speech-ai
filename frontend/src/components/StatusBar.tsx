interface StatusBarProps {
  fps: number;
  motionLevel: number;
  bufferFill: number;
  isConnected: boolean;
  showFPS: boolean;
}

export function StatusBar({
  fps,
  motionLevel,
  bufferFill,
  isConnected,
  showFPS,
}: StatusBarProps) {
  return (
    <div className="flex items-center gap-4 text-xs">
      {/* Connection status */}
      <div className="flex items-center gap-1.5">
        <div
          className={`w-2 h-2 rounded-full ${
            isConnected ? 'bg-green-500' : 'bg-red-500'
          }`}
        />
        <span className="text-gray-400">
          {isConnected ? 'Connected' : 'Disconnected'}
        </span>
      </div>

      {/* FPS counter */}
      {showFPS && (
        <div className="flex items-center gap-1.5">
          <span className="text-gray-500">FPS:</span>
          <span
            className={`font-mono ${
              fps > 20 ? 'text-green-400' : fps > 10 ? 'text-yellow-400' : 'text-red-400'
            }`}
          >
            {fps.toFixed(0)}
          </span>
        </div>
      )}

      {/* Motion level */}
      <div className="flex items-center gap-1.5">
        <span className="text-gray-500">Motion:</span>
        <div className="w-16 h-1.5 bg-gray-700 rounded-full overflow-hidden">
          <div
            className="h-full bg-cyan-500 rounded-full transition-all duration-200"
            style={{ width: `${motionLevel * 100}%` }}
          />
        </div>
      </div>

      {/* Buffer fill */}
      <div className="flex items-center gap-1.5">
        <span className="text-gray-500">Buffer:</span>
        <div className="w-16 h-1.5 bg-gray-700 rounded-full overflow-hidden">
          <div
            className="h-full bg-indigo-500 rounded-full transition-all duration-200"
            style={{ width: `${bufferFill * 100}%` }}
          />
        </div>
      </div>
    </div>
  );
}
