interface SuggestionPanelProps {
  suggestions: string[];
  onAccept: (suggestion: string) => void;
}

export function SuggestionPanel({ suggestions, onAccept }: SuggestionPanelProps) {
  if (suggestions.length === 0) return null;

  return (
    <div className="bg-gray-800/50 backdrop-blur-sm rounded-2xl p-5 border border-gray-700/50">
      <h3 className="text-gray-400 text-sm font-medium uppercase tracking-wider mb-3">
        Suggestions
      </h3>
      <div className="space-y-2">
        {suggestions.map((suggestion, index) => (
          <button
            key={`${suggestion}-${index}`}
            onClick={() => onAccept(suggestion)}
            className="slide-in w-full text-left px-4 py-3 bg-gray-700/30 hover:bg-indigo-600/20 
                       border border-gray-600/30 hover:border-indigo-500/40 rounded-xl 
                       text-gray-200 text-sm transition-all duration-200 
                       flex items-center gap-3 group"
            style={{ animationDelay: `${index * 0.05}s` }}
          >
            <span className="flex-shrink-0 w-6 h-6 rounded-full bg-indigo-500/20 
                           text-indigo-400 text-xs flex items-center justify-center 
                           font-mono group-hover:bg-indigo-500/30">
              {index + 1}
            </span>
            <span className="flex-1">{suggestion}</span>
            <svg
              className="w-4 h-4 text-gray-500 group-hover:text-indigo-400 transition-colors"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M13 7l5 5m0 0l-5 5m5-5H6"
              />
            </svg>
          </button>
        ))}
      </div>
    </div>
  );
}
