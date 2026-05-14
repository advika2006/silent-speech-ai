import { useState, useEffect } from 'react';
import type { EmergencyPhrase } from '../types';

interface EmergencyPanelProps {
  onSelect: (text: string) => void;
}

export function EmergencyPanel({ onSelect }: EmergencyPanelProps) {
  const [phrases, setPhrases] = useState<EmergencyPhrase[]>([]);
  const [isExpanded, setIsExpanded] = useState(false);

  useEffect(() => {
    fetch('/api/emergency-phrases')
      .then((res) => res.json())
      .then((data) => setPhrases(data.phrases || []))
      .catch(() => {
        // Use fallback phrases
        setPhrases([
          { id: 1, text: 'Help me', category: 'emergency', icon: '🆘' },
          { id: 2, text: 'Call doctor', category: 'emergency', icon: '🏥' },
          { id: 3, text: 'Need assistance', category: 'emergency', icon: '🤝' },
          { id: 4, text: 'I am in pain', category: 'emergency', icon: '💊' },
          { id: 5, text: 'I need water', category: 'basic', icon: '💧' },
          { id: 6, text: 'Yes', category: 'response', icon: '✅' },
          { id: 7, text: 'No', category: 'response', icon: '❌' },
          { id: 8, text: 'Thank you', category: 'social', icon: '🙏' },
        ]);
      });
  }, []);

  const emergencyPhrases = phrases.filter((p) => p.category === 'emergency');
  const otherPhrases = phrases.filter((p) => p.category !== 'emergency');

  return (
    <div className="bg-gray-800/50 backdrop-blur-sm rounded-2xl border border-gray-700/50 overflow-hidden">
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center justify-between p-4 hover:bg-gray-700/30 transition-colors"
      >
        <div className="flex items-center gap-2">
          <span className="text-xl">🆘</span>
          <span className="text-gray-300 font-medium text-sm">Quick Phrases</span>
        </div>
        <svg
          className={`w-4 h-4 text-gray-400 transition-transform ${
            isExpanded ? 'rotate-180' : ''
          }`}
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
        </svg>
      </button>

      {isExpanded && (
        <div className="px-4 pb-4 space-y-3">
          {/* Emergency section */}
          <div>
            <p className="text-red-400 text-xs font-medium uppercase tracking-wider mb-2">
              Emergency
            </p>
            <div className="grid grid-cols-2 gap-2">
              {emergencyPhrases.map((phrase) => (
                <button
                  key={phrase.id}
                  onClick={() => onSelect(phrase.text)}
                  className="flex items-center gap-2 px-3 py-2.5 bg-red-500/10 hover:bg-red-500/20 
                             border border-red-500/20 hover:border-red-500/40 rounded-lg 
                             text-red-300 text-xs font-medium transition-all"
                >
                  <span>{phrase.icon}</span>
                  <span>{phrase.text}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Common phrases */}
          <div>
            <p className="text-gray-400 text-xs font-medium uppercase tracking-wider mb-2">
              Common
            </p>
            <div className="grid grid-cols-2 gap-2">
              {otherPhrases.map((phrase) => (
                <button
                  key={phrase.id}
                  onClick={() => onSelect(phrase.text)}
                  className="flex items-center gap-2 px-3 py-2.5 bg-gray-700/30 hover:bg-gray-700/50 
                             border border-gray-600/30 hover:border-gray-500/40 rounded-lg 
                             text-gray-300 text-xs font-medium transition-all"
                >
                  <span>{phrase.icon}</span>
                  <span>{phrase.text}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
