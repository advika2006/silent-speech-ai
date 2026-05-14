interface TranscriptEntry {
  text: string;
  timestamp: string;
  confidence: number;
}

interface TranscriptHistoryProps {
  entries: TranscriptEntry[];
  onSpeak: (text: string) => void;
  onClear: () => void;
}

export function TranscriptHistory({ entries, onSpeak, onClear }: TranscriptHistoryProps) {
  if (entries.length === 0) return null;

  return (
    <div className="bg-gray-800/50 backdrop-blur-sm rounded-2xl p-5 border border-gray-700/50">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-gray-400 text-sm font-medium uppercase tracking-wider">
          History
        </h3>
        <button
          onClick={onClear}
          className="text-gray-500 hover:text-gray-300 text-xs transition-colors"
        >
          Clear
        </button>
      </div>

      <div className="space-y-2 max-h-60 overflow-y-auto">
        {entries.map((entry, index) => (
          <div
            key={index}
            className="flex items-start gap-3 px-3 py-2 bg-gray-700/20 rounded-lg group"
          >
            <div className="flex-1 min-w-0">
              <p className="text-gray-200 text-sm truncate">{entry.text}</p>
              <p className="text-gray-500 text-xs mt-0.5">{entry.timestamp}</p>
            </div>
            <div className="flex items-center gap-2 flex-shrink-0">
              <span className="text-gray-500 text-xs font-mono">
                {(entry.confidence * 100).toFixed(0)}%
              </span>
              <button
                onClick={() => onSpeak(entry.text)}
                className="opacity-0 group-hover:opacity-100 p-1 hover:bg-gray-600 rounded transition-all"
                title="Text to Speech"
              >
                <svg className="w-3.5 h-3.5 text-gray-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                    d="M15.536 8.464a5 5 0 010 7.072m2.828-9.9a9 9 0 010 12.728M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z" />
                </svg>
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
